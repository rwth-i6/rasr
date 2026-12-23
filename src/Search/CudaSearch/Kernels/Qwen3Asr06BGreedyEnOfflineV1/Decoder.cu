/** Copyright 2026 RWTH Aachen University. All rights reserved.
 *
 *  Licensed under the RWTH ASR License (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.hltpr.rwth-aachen.de/rwth-asr/rwth-asr-license.html
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */
#include "Decoder.hh"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../Resources.cuh"
#include "../TransformerBlocks.cuh"

/*
 * The kernel works on up to MAX_ACTIVE segments at a time. Each of them has a slot of the cache for the keys and values of all
 * positions. The main loop has two parts:
 * - The prompt of new segments, i.e. the frames and the labels of the suffix. This is done in rounds of about ROUND_ROWS
 *   positions, as soon as there are enough free slots for the segments of the next round. The labels of the prefix before the
 *   frames are the same for all segments. A separate launch at the start writes their keys and values into all slots.
 * - A step for the last label of all active segments. Finished segments free their slot.
 * This keeps most slots in use until the last segments, since a step for few segments takes nearly as long as one for many.
 *
 * In both parts, all processed positions are the rows of dense buffers (`x`, `input`, `queries`, `context`, `hidden`). The
 * attention within the prompt consists of matrix products, too.
 *
 * The keys and values of all positions are kept in 8 bits for the steps. This halves the memory and the time to read them,
 * which would otherwise be the largest part of a step. In the prompt itself, the attention uses half precision.
 *
 * Some dimensions of the keys are much larger than the others and would leave few of the 8 bits to them. Therefore the keys are
 * divided by a constant factor per dimension, with which the query is multiplied.
 */
namespace Search {
namespace Qwen3Asr06BGreedyEnOfflineV1 {
namespace {

using namespace CudaKernel;

constexpr int   H             = HIDDEN;
constexpr int   QUERY_DIM     = HEADS * HEAD_DIM;
constexpr int   KEY_DIM       = KEY_HEADS * HEAD_DIM;
constexpr int   ATTENTION_IN  = QUERY_DIM + 2 * KEY_DIM;  // Queries, keys and values
constexpr int   KEY_QUERIES   = HEADS / KEY_HEADS;        // Heads of the query per head of the keys
constexpr int   CACHE_PARTS   = 2 * KEY_HEADS;            // Heads of the keys and values of a layer
constexpr int   TILE_ROWS     = 128;                      // Of the products for the prompt
constexpr int   ROUND_ROWS    = 4096;                     // Of the prompt, so that the buffers fit into the L2 cache
constexpr int   MAX_ACTIVE    = 256;                      // Segments
constexpr int   PROMPT_LABELS = PREFIX_LENGTH + SUFFIX_LENGTH;
constexpr int   MAX_POSITIONS = MAX_FRAMES + PROMPT_LABELS + MAX_LABELS - 1;  // The last label isn't processed anymore
constexpr float NORM_EPSILON  = 1e-6f;                                        // Of all normalizations

// The memory of `labelAttention`
static_assert(size_t(WARPS) * MAX_POSITIONS * (KEY_QUERIES * sizeof(float) + sizeof(short)) <= SHARED_BYTES);

struct Segment {
    int nFrames, firstFrame;
    int roundRow;  // Row of the first position in its round

    __host__ __device__ int promptLength() const {
        return nFrames + PROMPT_LABELS;
    }
    // Without the prefix
    __host__ __device__ int nRows() const {
        return nFrames + SUFFIX_LENGTH;
    }
};

struct Row {
    int segment, position;
};

// Rows of the prompt or of a step
struct Rows {
    Row const* rows;
    int        n;
    int        begin, end;  // Segments of a round of the prompt, 0 for the others
    bool       prefix;      // Whether these are the labels of the prefix

    __device__ __forceinline__ bool prompt() const {
        return prefix or begin < end;
    }
};

struct Control {
    BarrierState barrier;
    int          nNext, nRows;   // Segments of the next step
    int          nFreed, nFree;  // Slots
};

struct LayerWeights {
    half const * attentionIn, *attentionOut, *mlpIn, *mlpOut;
    float const *inputNorm, *mlpNorm;
    float const *queryNorm, *keyNorm;  // For each head
};

struct Args {
    half const*  embedding;
    float const* outputNorm;
    float const *cosine, *sine;  // [MAX_POSITIONS, HEAD_DIM / 2]
    LayerWeights layers[LAYERS];
    int          prefix[PREFIX_LENGTH], suffix[SUFFIX_LENGTH], end[2];
    // Input
    InputChunk const* chunks;
    Segment const*    segments;
    int const*        rounds;  // First segment of each round, and the number of segments
    int               nChunks, nSegments, nRounds;
    float const**     frames;
    // Keys and values: [layer, keys or values, cacheRows, KEY_HEADS, HEAD_DIM]. A block reads all heads at the same time, so
    // they are next to each other in memory.
    signed char* cache;
    float*       cacheScales;
    size_t       cacheRows;
    int*         slots;  // Of each segment
    int*         freeSlots;
    int          nSlots, slotRows;
    Row*         promptRows;
    Row *        rows, *nextRows;  // Last label of the active segments
    int *        tokens, *nextTokens;
    float*       x;
    half *       input, *queries, *context, *hidden;
    half *       promptKeys, *promptValues;
    half *       prefixKeys, *prefixValues;  // [LAYERS, PREFIX_LENGTH, KEY_DIM]
    bool         prefixOnly;                 // Whether this launch only computes the prefix

    half* promptOutput;  // Of the last position of the new segments
    u64*  best;
    // Result
    int*        labels;  // [segment, MAX_LABELS]
    int*        nLabels;
    Control*    control;
    Plan const *attentionOutPlan, *mlpInPlan, *mlpOutPlan, *outputPlan;  // For each number of blocks of 16 rows

    // Index of a row in `cache`. `part`: head of the keys, or KEY_HEADS + head of the values. `row`: see `cacheRows`
    __device__ __forceinline__ size_t cacheRow(int layer, int part, int row) const {
        return ((size_t(layer) * 2 + part / KEY_HEADS) * cacheRows + row) * KEY_HEADS + part % KEY_HEADS;
    }
};

__device__ __forceinline__ Row loadRow(Row const* rows, int i) {
    int2 const v = __ldcg(reinterpret_cast<int2 const*>(rows + i));
    return {v.x, v.y};
}

/*
 * Queries, keys and values: each tile has all columns of one head. The queries are written for the attention of these rows,
 * the keys and values to the cache and, for the prompt, also in half precision.
 */
struct AttentionIn : HalfRows {
    Args const* args;
    int         layer;
    Rows        rows;

    // Rotates each value of the first half of the row together with the one of the second half
    __device__ static __forceinline__ float4 rotate(float4 v, float4 cosine, float4 sine) {
        float const sign  = (threadIdx.x & 31) < 16 ? -1.0f : 1.0f;
        auto const  other = [](float y) { return __shfl_xor_sync(~0u, y, 16); };
        return make_float4(v.x * cosine.x + sign * other(v.x) * sine.x, v.y * cosine.y + sign * other(v.y) * sine.y,
                           v.z * cosine.z + sign * other(v.z) * sine.z, v.w * cosine.w + sign * other(v.w) * sine.w);
    }

    __device__ static __forceinline__ void store(half* row, float4 v) {
        half2 const result[2]                           = {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
        reinterpret_cast<uint2*>(row)[threadIdx.x & 31] = *reinterpret_cast<uint2 const*>(result);
    }

    __device__ __forceinline__ void finish(NoArgs, char* shared, RowId const*, Accumulator& acc, Tile const& t) const {
        constexpr int LOADS     = 4;  // Rows at once, because of the latency of the memory
        float* const  all       = reinterpret_cast<float*>(shared);
        int2* const   positions = reinterpret_cast<int2*>(all + TILE_ROWS * HEAD_DIM);  // Position and row of the cache
        if (threadIdx.x < t.nRows) {
            Row const row          = loadRow(rows.rows, t.row0 + threadIdx.x);
            positions[threadIdx.x] = make_int2(row.position, rows.prefix ? row.position : __ldcg(args->slots + row.segment) * args->slotRows + row.position);
        }
        FOR_ROWS {
            FOR_COLS {
                *reinterpret_cast<float2*>(all + r * HEAD_DIM + c - t.col0) = make_float2(acc[m][n][half16 * 2], acc[m][n][half16 * 2 + 1]);
            }
        }
        __syncthreads();
        int const           lane = threadIdx.x & 31, head = t.col0 / HEAD_DIM, part = head - HEADS;
        bool const          isQuery = head < HEADS, isValue = part >= KEY_HEADS;
        LayerWeights const& w    = args->layers[layer];
        float const*        norm = (isQuery ? w.queryNorm + head * HEAD_DIM : w.keyNorm + part * HEAD_DIM) + lane * 4;
        for (int r0 = threadIdx.x >> 5; r0 < t.nRows; r0 += LOADS * WARPS) {
            float4 cosine[LOADS], sine[LOADS];
#pragma unroll
            for (int i = 0; i < LOADS; ++i) {
                if (int const r = r0 + i * WARPS; r < t.nRows and not isValue) {
                    int const offset = positions[r].x * (HEAD_DIM / 2) + (lane & 15) * 4;
                    cosine[i]        = *reinterpret_cast<float4 const*>(args->cosine + offset);
                    sine[i]          = *reinterpret_cast<float4 const*>(args->sine + offset);
                }
            }
#pragma unroll
            for (int i = 0; i < LOADS; ++i) {
                int const r = r0 + i * WARPS;
                if (r >= t.nRows) {
                    break;
                }
                float4 v = reinterpret_cast<float4 const*>(all + r * HEAD_DIM)[lane];
                if (not isValue) {
                    v = rotate(normalizeHead(v, norm, NORM_EPSILON), cosine[i], sine[i]);
                }
                if (isQuery) {
                    store(args->queries + size_t(t.row0 + r) * QUERY_DIM + head * HEAD_DIM, v);
                    continue;
                }
                if (rows.prompt()) {
                    store((isValue ? args->promptValues : args->promptKeys) + size_t(t.row0 + r) * KEY_DIM + part % KEY_HEADS * HEAD_DIM, v);
                }
                if (rows.prefix) {
                    store((isValue ? args->prefixValues : args->prefixKeys) + size_t(layer * PREFIX_LENGTH + positions[r].x) * KEY_DIM + part % KEY_HEADS * HEAD_DIM, v);
                }
                for (int slot = 0; slot < (rows.prefix ? args->nSlots : 1); ++slot) {
                    storeQuantized(args->cache, args->cacheScales, args->cacheRow(layer, part, slot * args->slotRows + positions[r].y), v);
                }
            }
        }
    }
};

/*
 * Attention within the prompt with matrix products. A block computes one head for up to 64 consecutive positions of a segment.
 * It goes through the keys and values in chunks of 64 positions and keeps the sums for the softmax over the previous chunks.
 */
constexpr int UNIT = 64;
static_assert(UNIT == CHUNK);

// As `chunkIndex`, for rows of HEAD_DIM values
__device__ __forceinline__ int valueIndex(int row, int k) {
    return row * HEAD_DIM + (k ^ (row & 7) * 8);
}

__device__ __forceinline__ void loadMatrixTransposed(unsigned (&r)[4], half const* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(shared)));
}

// Add the product of 16 rows of `weights` (see `chunkIndex`) and columns `col0` to `col0` + 63 of the 64 rows of `values`
__device__ __forceinline__ void addValues(float (&sums)[8][4], half const* weights, half const* values, int col0) {
    int const lane = threadIdx.x & 31;
    int const row = lane & 7, second = (lane >> 3) & 1, upper = lane >> 4;
    unsigned  partial[8][2] = {};
#pragma unroll
    for (int k = 0; k < UNIT; k += 16) {
        unsigned x[4], y[4][4];
        loadMatrix(x, weights + chunkIndex(second * 8 + row, k + upper * 8));
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            loadMatrixTransposed(y[n], values + valueIndex(k + second * 8 + row, col0 + (n * 2 + upper) * 8));
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            multiplyAdd(partial[n], x, y[n >> 1][(n & 1) * 2], y[n >> 1][(n & 1) * 2 + 1]);
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 const sum = __half22float2(*reinterpret_cast<half2*>(&partial[n][i]));
            sums[n][i * 2] += sum.x;
            sums[n][i * 2 + 1] += sum.y;
        }
    }
}

// Rows `row0` + `first` to `row0` + `first` + 63 of a segment that starts in row `row0` and has `length` rows. Before them, it has
// `nBefore` positions whose keys and values are in `prefixKeys` and `prefixValues`.
__device__ __noinline__ void promptAttentionUnit(Args const& args, char* shared, int layer, int row0, int nBefore, int length, int first, int head) {
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = lane >> 2, inGroup = lane & 3;
    int const warpRow = (warp >> 1) * 16, side = warp & 1;

    struct Stage {
        half keys[2][UNIT * CHUNK];
        half values[UNIT * HEAD_DIM];
    };
    struct Shared {
        half  queries[2][UNIT * CHUNK];
        Stage stages[2];
        half  weights[UNIT * CHUNK];
        float exchange[2][UNIT];
    };
    static_assert(sizeof(Shared) <= SHARED_BYTES);
    Shared& s = *reinterpret_cast<Shared*>(shared);

    int const  nRows = min(UNIT, length - first), keyHead = head / KEY_QUERIES;
    auto const load = [&](int chunk) {
        Stage& stage = s.stages[chunk & 1];
        for (int i = tid; i < UNIT * HEAD_DIM / 8; i += THREADS) {
            int const r = i / (HEAD_DIM / 8), k = i % (HEAD_DIM / 8) * 8;
            // The positions after the end have no weight, but need valid values
            int const    row    = min(chunk * UNIT + r - nBefore, length - 1);
            bool const   prefix = row < 0;
            size_t const offset = size_t(prefix ? layer * PREFIX_LENGTH + nBefore + row : row0 + row) * KEY_DIM + keyHead * HEAD_DIM + k;
            copyAsync(stage.keys[k / CHUNK] + chunkIndex(r, k % CHUNK), (prefix ? args.prefixKeys : args.promptKeys) + offset);
            copyAsync(stage.values + valueIndex(r, k), (prefix ? args.prefixValues : args.promptValues) + offset);
        }
        commitGroup();
    };
    for (int i = tid; i < nRows * HEAD_DIM / 8; i += THREADS) {
        int const r = i / (HEAD_DIM / 8), k = i % (HEAD_DIM / 8) * 8;
        copyAsync(s.queries[k / CHUNK] + chunkIndex(r, k % CHUNK), args.queries + size_t(row0 + first + r) * QUERY_DIM + head * HEAD_DIM + k);
    }
    load(0);

    int const nChunks    = (nBefore + first + nRows - 1) / UNIT + 1;
    float     sums[8][4] = {};
    float     best[2] = {-INFINITY, -INFINITY}, total[2] = {};  // Of the two rows of this thread
    for (int chunk = 0; chunk < nChunks; ++chunk) {
        if (chunk + 1 < nChunks) {
            load(chunk + 1);
            waitGroup<1>();
        }
        else {
            waitGroup<0>();
        }
        __syncthreads();
        Stage const& stage  = s.stages[chunk & 1];
        Accumulator  scores = {};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            multiplyChunk<1, 4>(scores, s.queries[k] + warpRow * CHUNK, stage.keys[k] + side * 32 * CHUNK);
        }
        float largest[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            int const r = warpRow + half16 * 8 + group;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float& score = scores[0][n][half16 * 2 + i];
                    if (chunk * UNIT + side * 32 + n * 8 + inGroup * 2 + i > nBefore + first + r) {
                        score = -INFINITY;
                    }
                    largest[half16] = max(largest[half16], score);
                }
            }
            largest[half16] = max(largest[half16], __shfl_xor_sync(~0u, largest[half16], 1));
            largest[half16] = max(largest[half16], __shfl_xor_sync(~0u, largest[half16], 2));
            if (inGroup == 0) {
                s.exchange[side][r] = largest[half16];
            }
        }
        __syncthreads();
        float factor[2];
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            int const   r    = warpRow + half16 * 8 + group;
            float const next = max(best[half16], max(largest[half16], s.exchange[1 - side][r]));
            factor[half16]   = __expf(best[half16] - next);
            best[half16]     = next;
            total[half16] *= factor[half16];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float const a = __expf(scores[0][n][half16 * 2] - next), b = __expf(scores[0][n][half16 * 2 + 1] - next);
                total[half16] += a + b;
                *reinterpret_cast<half2*>(s.weights + chunkIndex(r, side * 32 + n * 8 + inGroup * 2)) = __floats2half2_rn(a, b);
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sums[n][half16 * 2] *= factor[half16];
                sums[n][half16 * 2 + 1] *= factor[half16];
            }
        }
        __syncthreads();
        addValues(sums, s.weights + warpRow * CHUNK, stage.values, side * 64);
        __syncthreads();  // The next chunk overwrites the stage and the weights
    }

#pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        total[half16] += __shfl_xor_sync(~0u, total[half16], 1);
        total[half16] += __shfl_xor_sync(~0u, total[half16], 2);
        if (inGroup == 0) {
            s.exchange[side][warpRow + half16 * 8 + group] = total[half16];
        }
    }
    __syncthreads();
#pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        int const r = warpRow + half16 * 8 + group;
        if (r >= nRows) {
            continue;
        }
        float const scale  = 1.0f / (s.exchange[0][r] + s.exchange[1][r]);
        half* const target = args.context + size_t(row0 + first + r) * QUERY_DIM + head * HEAD_DIM + side * 64;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            *reinterpret_cast<half2*>(target + n * 8 + inGroup * 2) = __floats2half2_rn(sums[n][half16 * 2] * scale, sums[n][half16 * 2 + 1] * scale);
        }
    }
    __syncthreads();
}

__device__ __noinline__ void promptAttention(Args const& args, char* shared, int layer, Rows rows) {
    if (rows.prefix) {
        if (blockIdx.x < HEADS) {
            promptAttentionUnit(args, shared, layer, 0, 0, rows.n, 0, blockIdx.x);
        }
        return;
    }
    int nBefore = 0;  // Units of the previous segments
    for (int i = rows.begin; i < rows.end; ++i) {
        Segment const segment = args.segments[i];
        int const     nUnits  = (segment.nRows() + UNIT - 1) / UNIT * HEADS;
        for (int unit = (blockIdx.x + nBlocks() - nBefore % nBlocks()) % nBlocks(); unit < nUnits; unit += nBlocks()) {
            promptAttentionUnit(args, shared, layer, segment.roundRow, PREFIX_LENGTH, segment.nRows(), unit / HEADS * UNIT, unit % HEADS);
        }
        nBefore += nUnits;
    }
}

// Attention of the last label of each segment. Each warp computes one head of the keys.
__device__ __noinline__ void labelAttention(Args const& args, char* shared, int layer, Rows rows) {
    static_assert(WARPS == KEY_HEADS);
    int const warp = threadIdx.x >> 5, part = lane().part;
    for (int i = blockIdx.x; i < rows.n; i += nBlocks()) {
        Row const             row       = loadRow(rows.rows, i);
        int const             n         = row.position + 1;
        float* const          weights   = reinterpret_cast<float*>(shared) + size_t(warp) * n * KEY_QUERIES;
        unsigned short* const positions = reinterpret_cast<unsigned short*>(shared + size_t(WARPS) * n * KEY_QUERIES * sizeof(float)) + size_t(warp) * n;
        float                 query[KEY_QUERIES][PART];
#pragma unroll
        for (int q = 0; q < KEY_QUERIES; ++q) {
            uint4 const* const p = reinterpret_cast<uint4 const*>(args.queries + size_t(i) * QUERY_DIM + (warp * KEY_QUERIES + q) * HEAD_DIM + part * PART);
            toFloat(query[q], __ldcg(p));
            toFloat(query[q] + 8, __ldcg(p + 1));
        }
        int const           first = __ldcg(args.slots + row.segment) * args.slotRows;
        size_t const        keys = args.cacheRow(layer, warp, first), values = args.cacheRow(layer, KEY_HEADS + warp, first);
        QuantizedRows const memory{args.cache + keys * HEAD_DIM, args.cache + values * HEAD_DIM, args.cacheScales + keys, args.cacheScales + values, KEY_HEADS};
        attend(memory, query, n, weights, positions, args.context + size_t(i) * QUERY_DIM + warp * KEY_QUERIES * HEAD_DIM);
        __syncthreads();  // The next row has other buffers
    }
}

// Set the state to the prompt of the segments of a round, and give them the last `nFree` free slots
__device__ __noinline__ void embedPrompt(Args const& args, unsigned& generation, Rows rows, int nFree) {
    for (int i = rows.begin + blockIdx.x; i < rows.end; i += nBlocks()) {
        Segment const segment = args.segments[i];
        if (threadIdx.x == 0) {
            args.slots[i] = __ldcg(args.freeSlots + nFree - 1 - (i - rows.begin));
        }
        for (int k = threadIdx.x; k < segment.nRows(); k += THREADS) {
            args.promptRows[segment.roundRow + k] = {i, PREFIX_LENGTH + k};
        }
    }
    barrier(&args.control->barrier, generation, [] {});
    for (int i = blockIdx.x; i < rows.n; i += nBlocks()) {
        Row const     row     = loadRow(rows.rows, i);
        Segment const segment = args.segments[row.segment];
        int const     frame = row.position - PREFIX_LENGTH, afterFrames = frame - segment.nFrames;
        float4* const x = reinterpret_cast<float4*>(args.x + size_t(i) * H);
        if (afterFrames < 0) {
            x[threadIdx.x] = reinterpret_cast<float4 const*>(loadPointer(args.frames + segment.firstFrame + frame))[threadIdx.x];
        }
        else {
            loadEmbedding(x, args.embedding + size_t(args.suffix[afterFrames]) * H);
        }
    }
}

// Set the state to the embedding of the last labels
__device__ __noinline__ void embedLabels(Args const& args, int nRows) {
    for (int i = blockIdx.x; i < nRows; i += nBlocks()) {
        loadEmbedding(reinterpret_cast<float4*>(args.x + size_t(i) * H), args.embedding + size_t(__ldcg(args.tokens + i)) * H);
    }
}

// Copy a row of the normalized state
__device__ __forceinline__ void copyRow(half* target, half const* source) {
    reinterpret_cast<uint2*>(target)[threadIdx.x] = __ldcg(reinterpret_cast<uint2 const*>(source) + threadIdx.x);
}

// Split of a product. The prompt has many rows, so that only the size of the tiles matters.
__device__ __forceinline__ Plan choosePlan(Plan const* plans, bool prompt, int nRows, int colTiles) {
    if (prompt) {
        return {(nRows + TILE_ROWS - 1) / TILE_ROWS, colTiles, 4};
    }
    return plans[(nRows + 15) / 16];
}

// Run all layers for the rows in `x`, and store the normalized output in `input`
__device__ __forceinline__ void runLayers(Args const& args, char* shared, unsigned& generation, Rows rows) {
    int const      nRows = rows.n, rowBlocks = (nRows + 15) / 16;
    bool const     prompt         = rows.prompt();
    auto const     sync           = [&] { barrier(&args.control->barrier, generation, [] {}); };
    auto const     normalizeState = [&](float const* weights) { normalize<H>(args.x, args.input, shared, weights, NORM_EPSILON, nRows); };
    HalfRows const input{args.input, H};
    // One tile per head. In the steps, there are 4 rows of tiles to use all blocks.
    Plan const attentionIn{prompt ? (nRows + TILE_ROWS - 1) / TILE_ROWS : max(min(4, rowBlocks), (rowBlocks + 7) / 8), ATTENTION_IN / HEAD_DIM, 4};
    normalizeState(args.layers[0].inputNorm);
    sync();
    for (int layer = 0; layer < LAYERS; ++layer) {
        LayerWeights const& w = args.layers[layer];
        product<H>(shared, AttentionIn{input, &args, layer, rows}, w.attentionIn, nRows, ATTENTION_IN, attentionIn);
        sync();
        if (prompt) {
            promptAttention(args, shared, layer, rows);
        }
        else {
            labelAttention(args, shared, layer, rows);
        }
        sync();
        product<QUERY_DIM>(shared, Add{{args.context, QUERY_DIM}, args.x, H}, w.attentionOut, nRows, H, choosePlan(args.attentionOutPlan, prompt, nRows, 8));
        sync();
        normalizeState(w.mlpNorm);
        sync();
        product<H>(shared, GatedUnits{input, args.hidden, FEED_FORWARD}, w.mlpIn, nRows, 2 * FEED_FORWARD, choosePlan(args.mlpInPlan, prompt, nRows, 39));
        sync();
        product<FEED_FORWARD>(shared, Add{{args.hidden, FEED_FORWARD}, args.x, H}, w.mlpOut, nRows, H, choosePlan(args.mlpOutPlan, prompt, nRows, 8));
        sync();
        normalizeState(layer + 1 < LAYERS ? args.layers[layer + 1].inputNorm : args.outputNorm);
        sync();
    }
}

// Compute the keys and values of the prefix
__device__ __forceinline__ void runPrefix(Args const& args, char* shared, unsigned& generation) {
    if (blockIdx.x < PREFIX_LENGTH) {
        loadEmbedding(reinterpret_cast<float4*>(args.x + blockIdx.x * H), args.embedding + size_t(args.prefix[blockIdx.x]) * H);
        if (threadIdx.x == 0) {
            args.promptRows[blockIdx.x] = {0, int(blockIdx.x)};
        }
    }
    barrier(&args.control->barrier, generation, [] {});
    runLayers(args, shared, generation, {args.promptRows, PREFIX_LENGTH, 0, 0, true});
}

__global__ void decodeKernel(Args args) {
    extern __shared__ char shared[];
    Control*               control    = args.control;
    unsigned               generation = 0;
    auto const             sync       = [&] { barrier(&control->barrier, generation, [] {}); };

    if (args.prefixOnly) {
        runPrefix(args, shared, generation);
        return;
    }
    findFrames(args.frames, args.chunks, args.nChunks, H);
    sync();
    int nActive = 0, nFree = args.nSlots;
    for (int round = 0; nActive > 0 or round < args.nRounds;) {
        // A round never has more segments than there are slots
        int nNew = 0;
        for (; round < args.nRounds and args.rounds[round + 1] - args.rounds[round] <= nFree; ++round) {
            int const     begin = args.rounds[round], end = args.rounds[round + 1];
            Segment const last = args.segments[end - 1];
            Rows const    rows{args.promptRows, last.roundRow + last.nRows(), begin, end, false};
            embedPrompt(args, generation, rows, nFree);
            sync();
            runLayers(args, shared, generation, rows);
            for (int i = begin + blockIdx.x; i < end; i += nBlocks()) {
                Segment const segment = args.segments[i];
                int const     index   = nNew + i - begin;
                copyRow(args.promptOutput + size_t(index) * H, args.input + size_t(segment.roundRow + segment.nRows() - 1) * H);
                if (threadIdx.x == 0) {
                    args.rows[nActive + index] = {i, segment.promptLength() - 1};
                }
            }
            sync();
            nNew += end - begin;
            nFree -= end - begin;
        }
        if (nActive > 0) {
            embedLabels(args, nActive);
            sync();
            runLayers(args, shared, generation, {args.rows, nActive, 0, 0, false});
        }
        for (int i = blockIdx.x; i < nNew; i += nBlocks()) {
            copyRow(args.input + size_t(nActive + i) * H, args.promptOutput + size_t(i) * H);
        }
        sync();

        int const nRows = nActive + nNew;
        product<H>(shared, OutputLayer{{args.input, H}, args.best}, args.embedding, nRows, N_LABELS, args.outputPlan[(nRows + 15) / 16]);
        sync();
        for (int i = blockIdx.x * THREADS + threadIdx.x; i < nRows; i += nBlocks() * THREADS) {
            Row const row      = loadRow(args.rows, i);
            int const label    = keyLabel(__ldcg(args.best + i));
            int const position = row.position + 1, nLabels = position - args.segments[row.segment].promptLength();
            args.best[i]     = 0;
            bool const isEnd = label == args.end[0] or label == args.end[1];
            if (not isEnd) {
                args.labels[size_t(row.segment) * MAX_LABELS + nLabels] = label;
                args.nLabels[row.segment]                               = nLabels + 1;
            }
            if (isEnd or nLabels + 1 == MAX_LABELS) {
                args.freeSlots[nFree + atomicAdd(&control->nFreed, 1)] = __ldcg(args.slots + row.segment);
            }
            else {
                int const next        = atomicAdd(&control->nNext, 1);
                args.nextRows[next]   = {row.segment, position};
                args.nextTokens[next] = label;
            }
        }
        barrier(&control->barrier, generation, [&] {
            control->nRows  = control->nNext;
            control->nFree  = nFree + control->nFreed;
            control->nNext  = 0;
            control->nFreed = 0;
        });
        nActive           = __ldcg(&control->nRows);
        nFree             = __ldcg(&control->nFree);
        Row* const rows   = args.rows;
        args.rows         = args.nextRows;
        args.nextRows     = rows;
        int* const tokens = args.tokens;
        args.tokens       = args.nextTokens;
        args.nextTokens   = tokens;
    }
}

/*
 * Factors by which the keys are divided, for each head. Expected size of the values for random input. The factor of two values
 * that are rotated together must be the same.
 */
std::vector<float> keyFactors(std::vector<float> const& projection, std::vector<float> const& norm) {
    std::vector<float> factors;
    for (int head = 0; head < KEY_HEADS; ++head) {
        std::vector<double> squares(HEAD_DIM);
        double              sum = 0.0;
        for (int i = 0; i < HEAD_DIM; ++i) {
            for (int k = 0; k < H; ++k) {
                double const w = projection[size_t(head * HEAD_DIM + i) * H + k];
                squares[i] += w * w;
            }
            sum += squares[i];
        }
        for (int i = 0; i < HEAD_DIM; ++i) {
            double pair = 0.0;
            for (int k : {i % (HEAD_DIM / 2), i % (HEAD_DIM / 2) + HEAD_DIM / 2}) {
                pair += squares[k] / (sum / HEAD_DIM) * norm[k] * norm[k];
            }
            factors.push_back(pair > 0.0 ? std::sqrt(pair) : 1.0);
        }
    }
    return factors;
}

}  // namespace

struct Decoder::Impl {
    Args        args{};
    Resources   resources;
    size_t      maxRoundRows;
    int*        slots;  // All of them
    int *       hostRounds, *deviceRounds;
    Segment *   hostSegments, *deviceSegments;
    InputChunk *hostChunks, *deviceChunks;
    int *       hostLabels, *hostNLabels;

    Impl(Weights const& weights, int maxSegments, int maxSegmentFrames);
};

Decoder::Impl::Impl(Weights const& weights, int maxSegments, int maxSegmentFrames)
        : resources(reinterpret_cast<void const*>(decodeKernel)) {
    Args&      a      = args;
    auto const upload = [&](std::vector<float> const& matrix, int cols) { return resources.uploadMatrix({{matrix.data(), int(matrix.size() / cols)}}, cols); };
    a.embedding       = upload(weights("embed_tokens"), H);
    for (int i = 0; i < LAYERS; ++i) {
        std::string const        layer = "layers." + std::to_string(i) + ".", attention = layer + "self_attn.";
        LayerWeights&            w     = a.layers[i];
        std::vector<float> const query = weights(attention + "q_proj"), key = weights(attention + "k_proj"), value = weights(attention + "v_proj");
        std::vector<float> const queryNorm = weights(attention + "q_norm"), keyNorm = weights(attention + "k_norm");
        std::vector<float> const factors = keyFactors(key, keyNorm);
        std::vector<float>       queryNorms, keyNorms;
        for (int head = 0; head < HEADS; ++head) {
            for (int k = 0; k < HEAD_DIM; ++k) {
                queryNorms.push_back(queryNorm[k] * factors[head / KEY_QUERIES * HEAD_DIM + k] / std::sqrt(float(HEAD_DIM)));
            }
        }
        for (int k = 0; k < KEY_DIM; ++k) {
            keyNorms.push_back(keyNorm[k % HEAD_DIM] / factors[k]);
        }
        w.attentionIn  = resources.uploadMatrix({{query.data(), QUERY_DIM}, {key.data(), KEY_DIM}, {value.data(), KEY_DIM}}, H);
        w.attentionOut = upload(weights(attention + "o_proj"), QUERY_DIM);
        w.mlpIn        = upload(interleaveRows(weights(layer + "mlp.gate_proj"), weights(layer + "mlp.up_proj"), H), H);
        w.mlpOut       = upload(weights(layer + "mlp.down_proj"), FEED_FORWARD);
        w.inputNorm    = resources.upload(weights(layer + "input_layernorm"));
        w.mlpNorm      = resources.upload(weights(layer + "post_attention_layernorm"));
        w.queryNorm    = resources.upload(queryNorms);
        w.keyNorm      = resources.upload(keyNorms);
    }
    a.outputNorm = resources.upload(weights("norm"));
    std::vector<float> cosine, sine;
    for (int position = 0; position < MAX_POSITIONS; ++position) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            double const angle = position / std::pow(1000000.0, 2.0 * i / HEAD_DIM);
            cosine.push_back(std::cos(angle));
            sine.push_back(std::sin(angle));
        }
    }
    a.cosine = resources.upload(cosine);
    a.sine   = resources.upload(sine);
    std::copy(PREFIX, PREFIX + PREFIX_LENGTH, a.prefix);
    std::copy(SUFFIX, SUFFIX + SUFFIX_LENGTH, a.suffix);
    std::copy(END, END + 2, a.end);

    size_t const B = maxSegments, maxFrames = B * maxSegmentFrames;
    size_t const maxPromptLength = maxSegmentFrames + PROMPT_LABELS;
    maxRoundRows                 = std::max(size_t(ROUND_ROWS), maxPromptLength);
    a.nSlots                     = std::min(maxSegments, MAX_ACTIVE);
    a.slotRows                   = maxPromptLength + MAX_LABELS - 1;
    a.cacheRows                  = size_t(a.nSlots) * a.slotRows;
    size_t const maxRows         = std::max(maxRoundRows, size_t(a.nSlots));
    a.cache                      = resources.device<signed char>(a.cacheRows * LAYERS * CACHE_PARTS * HEAD_DIM);
    a.cacheScales                = resources.device<float>(a.cacheRows * LAYERS * CACHE_PARTS);
    a.frames                     = resources.device<float const*>(maxFrames);
    a.slots                      = resources.device<int>(B);
    a.freeSlots                  = resources.device<int>(a.nSlots);
    a.promptRows                 = resources.device<Row>(maxRoundRows);
    a.rows                       = resources.device<Row>(a.nSlots);
    a.nextRows                   = resources.device<Row>(a.nSlots);
    a.tokens                     = resources.device<int>(a.nSlots);
    a.nextTokens                 = resources.device<int>(a.nSlots);
    a.x                          = resources.device<float>(maxRows * H);
    a.input                      = resources.device<half>(maxRows * H);
    a.queries                    = resources.device<half>(maxRows * QUERY_DIM);
    a.context                    = resources.device<half>(maxRows * QUERY_DIM);
    a.hidden                     = resources.device<half>(maxRows * FEED_FORWARD);
    a.promptKeys                 = resources.device<half>(maxRoundRows * KEY_DIM);
    a.promptValues               = resources.device<half>(maxRoundRows * KEY_DIM);
    a.prefixKeys                 = resources.device<half>(size_t(LAYERS) * PREFIX_LENGTH * KEY_DIM);
    a.prefixValues               = resources.device<half>(size_t(LAYERS) * PREFIX_LENGTH * KEY_DIM);
    a.promptOutput               = resources.device<half>(size_t(a.nSlots) * H);
    a.best                       = resources.device<u64>(a.nSlots);
    a.labels                     = resources.device<int>(B * MAX_LABELS);
    a.nLabels                    = resources.device<int>(B);
    a.control                    = resources.device<Control>(1);
    // Each round has at least one segment, and each chunk one frame
    deviceRounds   = resources.device<int>(B + 1);
    deviceSegments = resources.device<Segment>(B);
    deviceChunks   = resources.device<InputChunk>(maxFrames);
    hostRounds     = resources.host<int>(B + 1);
    hostSegments   = resources.host<Segment>(B);
    hostChunks     = resources.host<InputChunk>(maxFrames);
    hostLabels     = resources.host<int>(B * MAX_LABELS);
    hostNLabels    = resources.host<int>(B);
    a.rounds       = deviceRounds;
    a.segments     = deviceSegments;
    a.chunks       = deviceChunks;
    slots          = resources.host<int>(a.nSlots);
    std::iota(slots, slots + a.nSlots, 0);
    check(cudaMemset(a.best, 0, a.nSlots * sizeof(u64)), "memset");

    a.attentionOutPlan = resources.uploadPlans(a.nSlots, H / 8, QUERY_DIM);
    a.mlpInPlan        = resources.uploadPlans(a.nSlots, 2 * FEED_FORWARD / 8, H);
    a.mlpOutPlan       = resources.uploadPlans(a.nSlots, H / 8, FEED_FORWARD);
    a.outputPlan       = resources.uploadPlans(a.nSlots, N_LABELS / 8, H);

    a.prefixOnly = true;
    check(cudaMemsetAsync(a.control, 0, sizeof(Control), resources.stream), "memset");
    resources.launch(&a);
    check(cudaStreamSynchronize(resources.stream), "prefix");
    a.prefixOnly = false;
}

Decoder::Decoder(Weights const& weights, int maxSegments, int maxSegmentFrames)
        : impl_(new Impl(weights, maxSegments, maxSegmentFrames)) {}

Decoder::~Decoder() {
    delete impl_;
}

std::vector<std::vector<uint32_t>> Decoder::decode(std::vector<InputChunk> const& chunks, std::vector<int> const& lengths) {
    Args             args       = impl_->args;
    int              firstFrame = 0;
    size_t           roundRows  = 0;
    std::vector<int> firstFrames;
    std::vector<int> indices;  // Of the segments that aren't empty
    for (size_t i = 0; i < lengths.size(); ++i) {
        firstFrames.push_back(firstFrame);
        firstFrame += lengths[i];
        if (lengths[i] > 0) {
            indices.push_back(i);
        }
    }
    // The longest segments first, so that few slots are empty at the end
    std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) { return lengths[a] > lengths[b]; });
    for (size_t i = 0; i < indices.size(); ++i) {
        Segment   segment{lengths[indices[i]], firstFrames[indices[i]], 0};
        int const nInRound = args.nRounds == 0 ? 0 : i - impl_->hostRounds[args.nRounds - 1];
        if (args.nRounds == 0 or roundRows + segment.nRows() > impl_->maxRoundRows or nInRound == args.nSlots) {
            impl_->hostRounds[args.nRounds++] = i;
            roundRows                         = 0;
        }
        segment.roundRow       = roundRows;
        impl_->hostSegments[i] = segment;
        roundRows += segment.nRows();
    }
    size_t const n                  = indices.size();
    impl_->hostRounds[args.nRounds] = n;
    std::copy(chunks.begin(), chunks.end(), impl_->hostChunks);
    args.nSegments = n;
    args.nChunks   = chunks.size();

    cudaStream_t const stream = impl_->resources.stream;
    check(cudaMemcpyAsync(impl_->deviceRounds, impl_->hostRounds, (args.nRounds + 1) * sizeof(int), cudaMemcpyHostToDevice, stream), "copy of the rounds");
    check(cudaMemcpyAsync(impl_->deviceSegments, impl_->hostSegments, n * sizeof(Segment), cudaMemcpyHostToDevice, stream), "copy of the segments");
    check(cudaMemcpyAsync(impl_->deviceChunks, impl_->hostChunks, chunks.size() * sizeof(InputChunk), cudaMemcpyHostToDevice, stream), "copy of the chunks");
    check(cudaMemcpyAsync(args.freeSlots, impl_->slots, args.nSlots * sizeof(int), cudaMemcpyHostToDevice, stream), "copy of the slots");
    check(cudaMemsetAsync(args.control, 0, sizeof(Control), stream), "memset");
    check(cudaMemsetAsync(args.nLabels, 0, n * sizeof(int), stream), "memset");
    impl_->resources.launch(&args);
    check(cudaMemcpyAsync(impl_->hostNLabels, args.nLabels, n * sizeof(int), cudaMemcpyDeviceToHost, stream), "copy of the number of labels");
    check(cudaMemcpyAsync(impl_->hostLabels, args.labels, n * MAX_LABELS * sizeof(int), cudaMemcpyDeviceToHost, stream), "copy of the labels");
    check(cudaStreamSynchronize(stream), "search");
    std::vector<std::vector<uint32_t>> labels(lengths.size());
    for (size_t i = 0; i < n; ++i) {
        int const* const begin = impl_->hostLabels + i * MAX_LABELS;
        labels[indices[i]].assign(begin, begin + impl_->hostNLabels[i]);
    }
    return labels;
}

}  // namespace Qwen3Asr06BGreedyEnOfflineV1
}  // namespace Search
