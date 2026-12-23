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

#include "../BuildingBlocks.cuh"
#include "../Resources.cuh"

/*
 * The kernel first computes the keys and values of the cross attention for all frames of the batch, in 8 bits. Then it
 * runs one step for all labels of the prompt, and then one step per label for all segments that aren't finished.
 *
 * All segments have the same position in the sequence of labels. The new labels of the active segments are the rows of
 * dense buffers (`x`, `input`, `projected`, `hidden`, `context`), whose order changes when segments finish. Only the
 * caches of the attention stay at the place of the segment. In the step for the prompt, the rows of a segment are next to
 * each other, so that different blocks read its keys and values of the cross attention at the same time from the L2 cache.
 *
 * The keys and values of the cross attention are too large for the L2 cache, so that the memory bandwidth limits it.
 * Therefore they have 8 bits, and the values of frames with a very small weight are not read. The cross attention takes
 * about a third of the time on an RTX 4090. The matrix products take most of the rest and wait for the L2 cache.
 */
namespace Search {
namespace CohereTranscribe2GreedyEnOfflineV1 {
namespace {

using namespace CudaKernel;

constexpr int   H             = HIDDEN;
constexpr int   KEY_DIM       = KEY_HEADS * HEAD_DIM;
constexpr int   ATTENTION_IN  = H + 2 * KEY_DIM;         // Query, keys and values of the self attention
constexpr int   CROSS_PARTS   = LAYERS * 2 * HEADS;      // Heads of the keys and values of all layers
constexpr int   CROSS_COLS    = CROSS_PARTS * HEAD_DIM;  // Columns of the product that computes them
constexpr int   TILE_ROWS     = 128;                     // Of the products for all frames
constexpr float NORM_EPSILON  = 2.44140625e-10f;         // Of all normalizations
constexpr float MIN_WEIGHT    = 1.0f / 4096;             // Frames with less weight in the cross attention are skipped
constexpr int   PROJECTOR_COL = H / HEAD_DIM;            // Tiles per row, as for the keys and values

// New labels in a step: `count` positions from `position` on for each active segment
struct Step {
    int const* active;
    int        position, count, nRows;

    __device__ __forceinline__ int segment(int row) const {
        return __ldcg(active + row / count);
    }
    __device__ __forceinline__ int rowPosition(int row) const {
        return position + row % count;
    }
};

struct Control {
    BarrierState barrier;
    int          nActive, nNext;
};

struct LayerWeights {
    half const * attentionIn, *selfOut, *crossQuery, *crossOut, *mlpIn, *mlpOut;
    float const *inputNorm, *crossNorm, *mlpNorm, *queryNorm, *keyNorm, *crossQueryNorm;
};

struct Args {
    half const * projector, *crossIn, *embedding;
    float const* crossKeyNorms;  // Of all layers
    float const* outputNorm;
    float const *cosine, *sine;  // [MAX_POSITIONS, HEAD_DIM / 2]
    LayerWeights layers[LAYERS];
    int          prompt[PROMPT_LENGTH];
    // Input
    InputChunk const* chunks;
    int const *       lengths, *frameOffsets;
    int               nChunks, nActive, totalFrames;
    // Encoder states of a round
    float const** frames;
    half *        states, *projectedStates;
    // Attention: [CROSS_PARTS, totalFrames, HEAD_DIM] and [layer, keys or values, head, segment, position, HEAD_DIM]
    signed char* cross;
    float*       crossScales;
    half*        cache;
    int          maxSegments;
    int *        active[2], *tokens[2];  // Active segments and their last label
    // Rows
    float* x;
    half * input, *projected, *hidden, *context;
    u64*   best;
    // Result
    uint16_t*   labels;
    int*        nLabels;
    Control*    control;
    Plan const *attentionInPlan, *squarePlan, *mlpInPlan, *mlpOutPlan, *outputPlan;  // For each number of blocks of 16 rows
};

/*
 * Matrix products
 */

struct NoArgs {};

// Rows that are already in half precision
struct HalfRows {
    typedef half const* RowId;

    half const* rows;
    int         dim;

    __device__ __forceinline__ RowId rowId(NoArgs, int i) const {
        return rows + size_t(i) * dim;
    }
    __device__ __forceinline__ void load(NoArgs, half* dst, RowId row, int k) const {
        copyAsync(dst, row + k);
    }
};

// Stores the result in half precision
struct Store : HalfRows {
    half* target;
    int   targetDim;

    __device__ __forceinline__ void finish(NoArgs, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                *reinterpret_cast<half2*>(target + size_t(t.row0 + r) * targetDim + c) = __floats2half2_rn(acc[m][n][half16 * 2], acc[m][n][half16 * 2 + 1]);
            }
        }
    }
};

// Adds the result to the state of the decoder
struct Add : HalfRows {
    float* target;

    __device__ __forceinline__ void finish(NoArgs, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                float2* const p = reinterpret_cast<float2*>(target + size_t(t.row0 + r) * H + c);
                float2 const  y = __ldcg(p);
                *p              = make_float2(y.x + acc[m][n][half16 * 2], y.y + acc[m][n][half16 * 2 + 1]);
            }
        }
    }
};

// The rows of both matrices alternate, so that each thread has the gate and the value of its units
struct GatedUnits : HalfRows {
    half* target;

    __device__ __forceinline__ void finish(NoArgs, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                float const gate                                  = acc[m][n][half16 * 2];
                target[size_t(t.row0 + r) * FEED_FORWARD + c / 2] = __float2half(gate / (1.0f + __expf(-gate)) * acc[m][n][half16 * 2 + 1]);
            }
        }
    }
};

struct OutputLayer : HalfRows {
    u64* best;

    __device__ __forceinline__ void finish(NoArgs, char* shared, RowId const*, Accumulator& acc, Tile const& t) const {
        updateBest(best + t.row0, shared, acc, t, [](float score, int) { return score; });
    }
};

/*
 * Keys or values of the cross attention: each tile has all columns of one head. They are stored with 8 bits and one scale
 * per head and frame.
 */
struct CrossMemory : HalfRows {
    signed char* memory;
    float*       scales;
    float const* keyNorms;
    int          firstFrame, totalFrames;

    __device__ __forceinline__ void finish(NoArgs, char* shared, RowId const*, Accumulator& acc, Tile const& t) const {
        float* const all = reinterpret_cast<float*>(shared);
        FOR_ROWS {
            FOR_COLS {
                *reinterpret_cast<float2*>(all + r * HEAD_DIM + c - t.col0) = make_float2(acc[m][n][half16 * 2], acc[m][n][half16 * 2 + 1]);
            }
        }
        __syncthreads();
        int const    lane = threadIdx.x & 31;
        int const    part = t.col0 / HEAD_DIM, layer = part / (2 * HEADS);
        bool const   keys = part / HEADS % 2 == 0;
        float const* norm = keyNorms + layer * HEAD_DIM + lane * 4;
        for (int r = threadIdx.x >> 5; r < t.nRows; r += WARPS) {
            float4 v = reinterpret_cast<float4 const*>(all + r * HEAD_DIM)[lane];
            if (keys) {
                float const sum    = warpSum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
                float const factor = rsqrtf(sum / HEAD_DIM + NORM_EPSILON);
                v                  = make_float4(v.x * factor * norm[0], v.y * factor * norm[1], v.z * factor * norm[2], v.w * factor * norm[3]);
            }
            float const  largest                                    = warpMax(max(max(fabsf(v.x), fabsf(v.y)), max(fabsf(v.z), fabsf(v.w))));
            float const  scale                                      = max(largest, 1e-9f) / 127;
            auto const   round                                      = [&](float y) { return static_cast<signed char>(__float2int_rn(y / scale)); };
            size_t const row                                        = size_t(part) * totalFrames + firstFrame + t.row0 + r;
            reinterpret_cast<char4*>(memory + row * HEAD_DIM)[lane] = make_char4(round(v.x), round(v.y), round(v.z), round(v.w));
            if (lane == 0) {
                scales[row] = scale;
            }
        }
    }
};

// Compute the tiles of this block
template<int INNER, class Op>
__device__ __noinline__ void product(char* shared, Op op, half const* weights, int nRows, int nCols, Plan plan) {
    for (int i = blockIdx.x; i < plan.rowTiles * plan.colTiles; i += nBlocks()) {
        tile<INNER>(NoArgs(), shared, op, weights, nRows, nCols / 8, plan, i);
    }
}

/*
 * Attention: each warp computes one head for one segment. Its lanes are 4 groups, each of which reads a different frame,
 * and 8 parts of 16 values.
 */
constexpr int PART = HEAD_DIM / 8;

struct Lane {
    int part, group;
};

__device__ __forceinline__ Lane lane() {
    int const l = threadIdx.x & 31;
    return {l & 7, l >> 3};
}

__device__ __forceinline__ void toFloat(float* dst, uint4 raw) {
    half2 const* const h = reinterpret_cast<half2 const*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 const f = __half22float2(h[i]);
        dst[i * 2]     = f.x;
        dst[i * 2 + 1] = f.y;
    }
}

// Cross attention: 8 bits
struct CrossRows {
    static constexpr bool SKIP = true;

    struct Raw {
        uint4 values;
        float scale;
    };

    signed char const *keys, *values;
    float const *      keyScales, *valueScales;

    __device__ __forceinline__ Raw loadKey(int t, int part) const {
        return {__ldcg(reinterpret_cast<uint4 const*>(keys + size_t(t) * HEAD_DIM) + part), __ldcg(keyScales + t)};
    }
    __device__ __forceinline__ Raw loadValue(int t, int part) const {
        return {__ldcg(reinterpret_cast<uint4 const*>(values + size_t(t) * HEAD_DIM) + part), __ldcg(valueScales + t)};
    }
    __device__ static __forceinline__ void expand(float (&dst)[PART], Raw const& raw) {
        signed char const* const c = reinterpret_cast<signed char const*>(&raw.values);
#pragma unroll
        for (int i = 0; i < PART; ++i) {
            dst[i] = c[i];
        }
    }
    __device__ static __forceinline__ float scale(Raw const& raw) {
        return raw.scale;
    }
};

// Self attention: half precision
struct CacheRows {
    static constexpr bool SKIP = false;

    struct Raw {
        uint4 values[2];
    };

    half const *keys, *values;

    __device__ static __forceinline__ Raw load(half const* row, int part) {
        uint4 const* const p = reinterpret_cast<uint4 const*>(row + part * PART);
        return {{__ldcg(p), __ldcg(p + 1)}};
    }
    __device__ __forceinline__ Raw loadKey(int t, int part) const {
        return load(keys + t * HEAD_DIM, part);
    }
    __device__ __forceinline__ Raw loadValue(int t, int part) const {
        return load(values + t * HEAD_DIM, part);
    }
    __device__ static __forceinline__ void expand(float (&dst)[PART], Raw const& raw) {
        toFloat(dst, raw.values[0]);
        toFloat(dst + 8, raw.values[1]);
    }
    __device__ static __forceinline__ float scale(Raw const&) {
        return 1.0f;
    }
};

// Weighted sum of the values of `n` frames for one head. `weights` and `frames` are shared memory of this warp for `n`
// values each.
template<class Rows>
__device__ __forceinline__ void attend(Rows const& rows, float const (&query)[PART], int n, float* weights, unsigned short* frames, half* target) {
    constexpr int LOADS      = 4;  // Per thread at once, because of the latency of the memory
    auto const [part, group] = lane();
    int const          l     = threadIdx.x & 31;
    typename Rows::Raw raw[LOADS];
    float              values[PART];

    for (int t0 = 0; t0 < n; t0 += LOADS * 4) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const t = t0 + i * 4 + group; t < n) {
                raw[i] = rows.loadKey(t, part);
            }
        }
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            int const t   = t0 + i * 4 + group;
            float     sum = 0.0f;
            if (t < n) {
                Rows::expand(values, raw[i]);
#pragma unroll
                for (int k = 0; k < PART; ++k) {
                    sum += query[k] * values[k];
                }
            }
            sum += __shfl_xor_sync(~0u, sum, 1);
            sum += __shfl_xor_sync(~0u, sum, 2);
            sum += __shfl_xor_sync(~0u, sum, 4);
            if (part == 0 and t < n) {
                weights[t] = sum * Rows::scale(raw[i]);
            }
        }
    }
    __syncwarp();
    float best = -INFINITY, total = 0.0f;
    for (int t = l; t < n; t += 32) {
        best = max(best, weights[t]);
    }
    best = warpMax(best);
    for (int t = l; t < n; t += 32) {
        weights[t] = __expf(weights[t] - best);
        total += weights[t];
    }
    total = warpSum(total);

    int nUsed = n;
    if (Rows::SKIP) {
        // Move the used frames to the front. A thread only overwrites weights that have already been read.
        float const minimum = total * MIN_WEIGHT;
        nUsed               = 0;
        total               = 0.0f;
        for (int t0 = 0; t0 < n; t0 += 32) {
            int const      t    = t0 + l;
            float const    w    = t < n ? weights[t] : 0.0f;
            unsigned const used = __ballot_sync(~0u, w >= minimum and t < n);
            if (used >> l & 1) {
                int const i = nUsed + __popc(used & ((1u << l) - 1));
                weights[i]  = w;
                frames[i]   = t;
                total += w;
            }
            nUsed += __popc(used);
            __syncwarp();
        }
        total = warpSum(total);
    }

    float sums[PART] = {};
    for (int t0 = 0; t0 < nUsed; t0 += LOADS * 4) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const t = t0 + i * 4 + group; t < nUsed) {
                raw[i] = rows.loadValue(Rows::SKIP ? frames[t] : t, part);
            }
        }
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const t = t0 + i * 4 + group; t < nUsed) {
                float const w = weights[t] * Rows::scale(raw[i]);
                Rows::expand(values, raw[i]);
#pragma unroll
                for (int k = 0; k < PART; ++k) {
                    sums[k] += w * values[k];
                }
            }
        }
    }
    half result[PART];
#pragma unroll
    for (int k = 0; k < PART; ++k) {
        sums[k] += __shfl_xor_sync(~0u, sums[k], 8);
        sums[k] += __shfl_xor_sync(~0u, sums[k], 16);
        result[k] = __float2half(sums[k] / total);
    }
    if (group == 0) {
        reinterpret_cast<uint4*>(target + part * PART)[0] = reinterpret_cast<uint4 const*>(result)[0];
        reinterpret_cast<uint4*>(target + part * PART)[1] = reinterpret_cast<uint4 const*>(result)[1];
    }
}

// Normalized part `part` of the row of one head
__device__ __forceinline__ void loadNormalized(float (&dst)[PART], half const* row, float const* norm, int part) {
    uint4 const* const p = reinterpret_cast<uint4 const*>(row + part * PART);
    toFloat(dst, __ldcg(p));
    toFloat(dst + 8, __ldcg(p + 1));
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PART; ++k) {
        sum += dst[k] * dst[k];
    }
    sum += __shfl_xor_sync(~0u, sum, 1);
    sum += __shfl_xor_sync(~0u, sum, 2);
    sum += __shfl_xor_sync(~0u, sum, 4);
    float const factor = rsqrtf(sum / HEAD_DIM + NORM_EPSILON);
#pragma unroll
    for (int k = 0; k < PART; ++k) {
        dst[k] *= factor * norm[part * PART + k];
    }
}

// Rotary embedding: rotates each value of the first half of the row together with the one of the second half
__device__ __forceinline__ void rotate(Args const& args, float (&v)[PART], int position, int part) {
    int const offset = position * (HEAD_DIM / 2) + (part & 3) * PART;
#pragma unroll
    for (int k = 0; k < PART; ++k) {
        float const other = __shfl_xor_sync(~0u, v[k], 4);
        float const sine  = args.sine[offset + k];
        v[k]              = v[k] * args.cosine[offset + k] + (part < 4 ? -other : other) * sine;
    }
}

constexpr float QUERY_SCALE = 0.08838834764831845f;  // 1 / sqrt(HEAD_DIM)

// Shared memory of this warp for the attention over up to `n` frames
__device__ __forceinline__ void attentionBuffers(char* shared, int n, float*& weights, unsigned short*& frames) {
    int const warp = threadIdx.x >> 5;
    weights        = reinterpret_cast<float*>(shared) + size_t(warp) * n;
    frames         = reinterpret_cast<unsigned short*>(shared + size_t(WARPS) * n * sizeof(float)) + size_t(warp) * n;
}

__device__ __forceinline__ half* cacheRows(Args const& args, int layer, int values, int head, int segment) {
    return args.cache + ((size_t(layer * 2 + values) * KEY_HEADS + head) * args.maxSegments + segment) * MAX_POSITIONS * HEAD_DIM;
}

// Append the new keys and values of the self attention to the cache
__device__ __noinline__ void updateCache(Args const& args, int layer, Step step) {
    int const head = threadIdx.x >> 5, part = lane().part;
    if (head >= KEY_HEADS) {
        return;
    }
    for (int row = blockIdx.x; row < step.nRows; row += nBlocks()) {
        int const   segment = step.segment(row), position = step.rowPosition(row);
        half const* source = args.projected + size_t(row) * ATTENTION_IN + H + head * HEAD_DIM;
        float       key[PART];
        loadNormalized(key, source, args.layers[layer].keyNorm, part);
        rotate(args, key, position, part);
        if (lane().group == 0) {
            size_t const       offset      = position * HEAD_DIM + part * PART;
            half2* const       keyTarget   = reinterpret_cast<half2*>(cacheRows(args, layer, 0, head, segment) + offset);
            uint4* const       valueTarget = reinterpret_cast<uint4*>(cacheRows(args, layer, 1, head, segment) + offset);
            uint4 const* const value       = reinterpret_cast<uint4 const*>(source + KEY_DIM + part * PART);
#pragma unroll
            for (int k = 0; k < PART / 2; ++k) {
                keyTarget[k] = __floats2half2_rn(key[k * 2], key[k * 2 + 1]);
            }
            valueTarget[0] = __ldcg(value);
            valueTarget[1] = __ldcg(value + 1);
        }
    }
}

__device__ __noinline__ void selfAttention(Args const& args, char* shared, int layer, Step step) {
    static_assert(WARPS == HEADS);
    int const       warp = threadIdx.x >> 5, part = lane().part, keyHead = warp / (HEADS / KEY_HEADS);
    float*          weights;
    unsigned short* frames;
    attentionBuffers(shared, MAX_POSITIONS, weights, frames);
    for (int row = blockIdx.x; row < step.nRows; row += nBlocks()) {
        int const segment = step.segment(row), position = step.rowPosition(row);
        float     query[PART];
        loadNormalized(query, args.projected + size_t(row) * ATTENTION_IN + warp * HEAD_DIM, args.layers[layer].queryNorm, part);
        rotate(args, query, position, part);
#pragma unroll
        for (int k = 0; k < PART; ++k) {
            query[k] *= QUERY_SCALE;
        }
        CacheRows const rows{cacheRows(args, layer, 0, keyHead, segment), cacheRows(args, layer, 1, keyHead, segment)};
        attend(rows, query, position + 1, weights, frames, args.context + size_t(row) * H + warp * HEAD_DIM);
    }
}

__device__ __noinline__ void crossAttention(Args const& args, char* shared, int layer, Step step) {
    int const       warp = threadIdx.x >> 5, part = lane().part;
    float*          weights;
    unsigned short* frames;
    for (int row = blockIdx.x; row < step.nRows; row += nBlocks()) {
        int const segment = step.segment(row), n = args.lengths[segment], first = args.frameOffsets[segment];
        attentionBuffers(shared, n, weights, frames);
        float query[PART];
        loadNormalized(query, args.projected + size_t(row) * H + warp * HEAD_DIM, args.layers[layer].crossQueryNorm, part);
#pragma unroll
        for (int k = 0; k < PART; ++k) {
            query[k] *= QUERY_SCALE;
        }
        size_t const    keys = size_t(layer * 2 * HEADS + warp) * args.totalFrames + first, values = keys + size_t(HEADS) * args.totalFrames;
        CrossRows const rows{args.cross + keys * HEAD_DIM, args.cross + values * HEAD_DIM, args.crossScales + keys, args.crossScales + values};
        attend(rows, query, n, weights, frames, args.context + size_t(row) * H + warp * HEAD_DIM);
        __syncthreads();  // The next segment has other buffers
    }
}

// Normalized input of the next product. If `start` is set, the state starts with the embedding of the labels.
__device__ __noinline__ void normalize(Args const& args, char* shared, float const* norm, Step step, bool start, int const* tokens) {
    static_assert(H == THREADS * 4);
    float* const sums = reinterpret_cast<float*>(shared);
    int const    tid  = threadIdx.x;
    float4 const w    = reinterpret_cast<float4 const*>(norm)[tid];
    for (int row = blockIdx.x; row < step.nRows; row += nBlocks()) {
        float4* const x = reinterpret_cast<float4*>(args.x + size_t(row) * H) + tid;
        float4        v;
        if (start) {
            int const    token = step.count > 1 ? args.prompt[row % step.count] : __ldcg(tokens + row);
            uint2 const  raw   = reinterpret_cast<uint2 const*>(args.embedding + size_t(token) * H)[tid];
            float2 const a = __half22float2(*reinterpret_cast<half2 const*>(&raw.x)), b = __half22float2(*reinterpret_cast<half2 const*>(&raw.y));
            v  = make_float4(a.x, a.y, b.x, b.y);
            *x = v;
        }
        else {
            v = __ldcg(x);
        }
        float const sum = warpSum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if ((tid & 31) == 0) {
            sums[tid >> 5] = sum;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < WARPS; ++i) {
            total += sums[i];
        }
        float const factor                                          = rsqrtf(total / H + NORM_EPSILON);
        half2 const result[2]                                       = {__floats2half2_rn(v.x * factor * w.x, v.y * factor * w.y), __floats2half2_rn(v.z * factor * w.z, v.w * factor * w.w)};
        reinterpret_cast<uint2*>(args.input + size_t(row) * H)[tid] = *reinterpret_cast<uint2 const*>(result);
        __syncthreads();
    }
}

// Keys and values of the cross attention for all frames, in rounds of one row of tiles per block
__device__ __noinline__ void computeCrossMemory(Args const& args, char* shared, unsigned& generation) {
    auto const nothing = [] {};
    findFrames(args.frames, args.chunks, args.nChunks, ENCODER_DIM);
    barrier(&args.control->barrier, generation, nothing);
    int const roundFrames = nBlocks() * TILE_ROWS;
    for (int first = 0; first < args.totalFrames; first += roundFrames) {
        int const nFrames = min(roundFrames, args.totalFrames - first);
        for (int i = blockIdx.x; i < nFrames; i += nBlocks()) {
            float const* const source = loadPointer(args.frames + first + i);
            for (int k = threadIdx.x * 8; k < ENCODER_DIM; k += THREADS * 8) {
                loadAsHalf(args.states + size_t(i) * ENCODER_DIM + k, source + k);
            }
        }
        barrier(&args.control->barrier, generation, nothing);
        int const rowTiles = (nFrames + TILE_ROWS - 1) / TILE_ROWS;
        product<ENCODER_DIM>(shared, Store{{args.states, ENCODER_DIM}, args.projectedStates, H}, args.projector, nFrames, H, {rowTiles, PROJECTOR_COL, 4});
        barrier(&args.control->barrier, generation, nothing);
        CrossMemory const memory{{args.projectedStates, H}, args.cross, args.crossScales, args.crossKeyNorms, first, args.totalFrames};
        product<H>(shared, memory, args.crossIn, nFrames, CROSS_COLS, {rowTiles, CROSS_PARTS, 4});
        barrier(&args.control->barrier, generation, nothing);
    }
}

// Split of a product. The step for the prompt has many rows, so that only the size of the tiles matters.
__device__ __forceinline__ Plan choosePlan(Plan const* plans, Step const& step, int nCols) {
    if (step.count > 1) {
        return {(step.nRows + TILE_ROWS - 1) / TILE_ROWS, (nCols + 159) / 160, 4};
    }
    return plans[(step.nRows + 15) / 16];
}

__global__ void decodeKernel(Args args) {
    extern __shared__ char shared[];
    Control*               control    = args.control;
    unsigned               generation = 0;
    auto const             sync       = [&] { barrier(&control->barrier, generation, [] {}); };
    computeCrossMemory(args, shared, generation);

    int nActive = args.nActive;
    int list    = 0;
    for (int position = 0; nActive > 0; list = 1 - list) {
        int const      count  = position == 0 ? PROMPT_LENGTH : 1;
        Step const     step   = {args.active[list], position, count, nActive * count};
        int const      nRows  = step.nRows;
        Plan const     square = choosePlan(args.squarePlan, step, H);
        HalfRows const input{args.input, H}, context{args.context, H};
        normalize(args, shared, args.layers[0].inputNorm, step, true, args.tokens[list]);
        sync();
        for (int layer = 0; layer < LAYERS; ++layer) {
            LayerWeights const& w = args.layers[layer];
            product<H>(shared, Store{input, args.projected, ATTENTION_IN}, w.attentionIn, nRows, ATTENTION_IN, choosePlan(args.attentionInPlan, step, ATTENTION_IN));
            sync();
            updateCache(args, layer, step);
            if (count > 1) {  // Otherwise each block only uses its own rows
                sync();
            }
            else {
                __threadfence();
                __syncthreads();
            }
            selfAttention(args, shared, layer, step);
            sync();
            product<H>(shared, Add{context, args.x}, w.selfOut, nRows, H, square);
            sync();
            normalize(args, shared, w.crossNorm, step, false, nullptr);
            sync();
            product<H>(shared, Store{input, args.projected, H}, w.crossQuery, nRows, H, square);
            sync();
            crossAttention(args, shared, layer, step);
            sync();
            product<H>(shared, Add{context, args.x}, w.crossOut, nRows, H, square);
            sync();
            normalize(args, shared, w.mlpNorm, step, false, nullptr);
            sync();
            product<H>(shared, GatedUnits{input, args.hidden}, w.mlpIn, nRows, 2 * FEED_FORWARD, choosePlan(args.mlpInPlan, step, 2 * FEED_FORWARD));
            sync();
            product<FEED_FORWARD>(shared, Add{{args.hidden, FEED_FORWARD}, args.x}, w.mlpOut, nRows, H, choosePlan(args.mlpOutPlan, step, H));
            sync();
            normalize(args, shared, layer + 1 < LAYERS ? args.layers[layer + 1].inputNorm : args.outputNorm, step, false, nullptr);
            sync();
        }
        // Only the last position of each segment
        HalfRows const last{args.input + (count - 1) * H, count * H};
        product<H>(shared, OutputLayer{last, args.best}, args.embedding, nActive, N_LABELS, args.outputPlan[(nActive + 15) / 16]);
        sync();
        position += count;
        for (int i = blockIdx.x * THREADS + threadIdx.x; i < nActive; i += nBlocks() * THREADS) {
            int const segment = __ldcg(step.active + i), label = keyLabel(__ldcg(args.best + i));
            args.best[i] = 0;
            if (label == END) {
                continue;
            }
            int const n                                      = position - PROMPT_LENGTH;
            args.labels[size_t(segment) * MAX_POSITIONS + n] = label;
            args.nLabels[segment]                            = n + 1;
            if (position + 1 < MAX_POSITIONS) {
                int const next              = atomicAdd(&control->nNext, 1);
                args.active[1 - list][next] = segment;
                args.tokens[1 - list][next] = label;
            }
        }
        barrier(&control->barrier, generation, [&] {
            control->nActive = control->nNext;
            control->nNext   = 0;
        });
        nActive = __ldcg(&control->nActive);
    }
}

}  // namespace

struct Decoder::Impl {
    Args        args{};
    Resources   resources;
    int *       hostInput, *deviceInput;  // Lengths, frame offsets, active segments
    InputChunk *hostChunks, *deviceChunks;
    uint16_t*   hostLabels;
    int*        hostNLabels;

    Impl(Weights const& weights, int maxSegments, int maxSegmentFrames);
};

Decoder::Impl::Impl(Weights const& weights, int maxSegments, int maxSegmentFrames)
        : resources(reinterpret_cast<void const*>(decodeKernel)) {
    Args&      a      = args;
    auto const matrix = [&](std::string const& name) { return std::make_pair(weights.at(name).data(), int(weights.at(name).size())); };
    auto const upload = [&](std::vector<std::string> const& names, int cols) {
        std::vector<std::pair<float const*, int>> matrices;
        for (auto const& name : names) {
            matrices.emplace_back(matrix(name).first, matrix(name).second / cols);
        }
        return resources.uploadMatrix(matrices, cols);
    };
    std::vector<std::string> crossIn;
    std::vector<float>       crossKeyNorms;
    for (int i = 0; i < LAYERS; ++i) {
        std::string const layer = "decoder.layers." + std::to_string(i) + ".", self = layer + "self_attn.", cross = layer + "encoder_attn.";
        LayerWeights&     w            = a.layers[i];
        w.attentionIn                  = upload({self + "q_proj", self + "k_proj", self + "v_proj"}, H);
        w.selfOut                      = upload({self + "o_proj"}, H);
        w.crossQuery                   = upload({cross + "q_proj"}, H);
        w.crossOut                     = upload({cross + "o_proj"}, H);
        w.mlpOut                       = upload({layer + "mlp.down_proj"}, FEED_FORWARD);
        std::vector<float> const &gate = weights.at(layer + "mlp.gate_proj"), &up = weights.at(layer + "mlp.up_proj");
        std::vector<float>        both;
        both.reserve(gate.size() + up.size());
        for (size_t row = 0; row < gate.size(); row += H) {
            both.insert(both.end(), gate.begin() + row, gate.begin() + row + H);
            both.insert(both.end(), up.begin() + row, up.begin() + row + H);
        }
        w.mlpIn          = resources.uploadMatrix({{both.data(), 2 * FEED_FORWARD}}, H);
        w.inputNorm      = resources.upload(weights.at(layer + "input_layernorm"));
        w.crossNorm      = resources.upload(weights.at(layer + "post_attention_layernorm"));
        w.mlpNorm        = resources.upload(weights.at(layer + "final_layernorm"));
        w.queryNorm      = resources.upload(weights.at(self + "q_norm"));
        w.keyNorm        = resources.upload(weights.at(self + "k_norm"));
        w.crossQueryNorm = resources.upload(weights.at(cross + "q_norm"));
        crossIn.push_back(cross + "k_proj");
        crossIn.push_back(cross + "v_proj");
        auto const& norm = weights.at(cross + "k_norm");
        crossKeyNorms.insert(crossKeyNorms.end(), norm.begin(), norm.end());
    }
    a.crossIn       = upload(crossIn, H);
    a.crossKeyNorms = resources.upload(crossKeyNorms);
    a.projector     = upload({"multi_modal_projector.linear"}, ENCODER_DIM);
    a.embedding     = upload({"decoder.embed_tokens"}, H);
    a.outputNorm    = resources.upload(weights.at("decoder.norm"));
    std::vector<float> cosine, sine;
    for (int position = 0; position < MAX_POSITIONS; ++position) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            double const angle = position / std::pow(10000.0, 2.0 * i / HEAD_DIM);
            cosine.push_back(std::cos(angle));
            sine.push_back(std::sin(angle));
        }
    }
    std::copy(PROMPT, PROMPT + PROMPT_LENGTH, a.prompt);
    a.cosine = resources.upload(cosine);
    a.sine   = resources.upload(sine);

    size_t const B = maxSegments, maxFrames = B * maxSegmentFrames, roundFrames = size_t(resources.blocks()) * TILE_ROWS;
    size_t const maxRows = B * PROMPT_LENGTH;
    a.maxSegments        = maxSegments;
    a.frames             = resources.device<float const*>(maxFrames);
    a.states             = resources.device<half>(roundFrames * ENCODER_DIM);
    a.projectedStates    = resources.device<half>(roundFrames * H);
    a.cross              = resources.device<signed char>(maxFrames * CROSS_PARTS * HEAD_DIM);
    a.crossScales        = resources.device<float>(maxFrames * CROSS_PARTS);
    a.cache              = resources.device<half>(B * LAYERS * 2 * KEY_HEADS * MAX_POSITIONS * HEAD_DIM);
    a.active[1]          = resources.device<int>(B);
    a.tokens[0]          = resources.device<int>(B);
    a.tokens[1]          = resources.device<int>(B);
    a.x                  = resources.device<float>(maxRows * H);
    a.input              = resources.device<half>(maxRows * H);
    a.projected          = resources.device<half>(maxRows * ATTENTION_IN);
    a.hidden             = resources.device<half>(maxRows * FEED_FORWARD);
    a.context            = resources.device<half>(maxRows * H);
    a.best               = resources.device<u64>(B);
    a.labels             = resources.device<uint16_t>(B * MAX_POSITIONS);
    a.nLabels            = resources.device<int>(B);
    a.control            = resources.device<Control>(1);
    // Each chunk has at least one frame
    deviceInput  = resources.device<int>(3 * B);
    deviceChunks = resources.device<InputChunk>(maxFrames);
    hostInput    = resources.host<int>(3 * B);
    hostChunks   = resources.host<InputChunk>(maxFrames);
    hostLabels   = resources.host<uint16_t>(B * MAX_POSITIONS);
    hostNLabels  = resources.host<int>(B);
    check(cudaMemset(a.best, 0, B * sizeof(u64)), "memset");

    a.attentionInPlan = resources.uploadPlans(maxSegments, ATTENTION_IN / 8, H);
    a.squarePlan      = resources.uploadPlans(maxSegments, H / 8, H);
    a.mlpInPlan       = resources.uploadPlans(maxSegments, 2 * FEED_FORWARD / 8, H);
    a.mlpOutPlan      = resources.uploadPlans(maxSegments, H / 8, FEED_FORWARD);
    a.outputPlan      = resources.uploadPlans(maxSegments, N_LABELS / 8, H);
}

Decoder::Decoder(Weights const& weights, int maxSegments, int maxSegmentFrames)
        : impl_(new Impl(weights, maxSegments, maxSegmentFrames)) {}

Decoder::~Decoder() {
    delete impl_;
}

std::vector<std::vector<uint32_t>> Decoder::decode(std::vector<InputChunk> const& chunks, std::vector<int> const& lengths) {
    size_t const batch   = lengths.size();
    Args         args    = impl_->args;
    int*         input   = impl_->hostInput;
    int          nActive = 0, sum = 0;
    for (size_t i = 0; i < batch; ++i) {
        input[i]         = lengths[i];
        input[batch + i] = sum;
        sum += lengths[i];
        if (lengths[i] > 0) {
            input[2 * batch + nActive] = i;
            ++nActive;
        }
    }
    std::copy(chunks.begin(), chunks.end(), impl_->hostChunks);
    args.nActive      = nActive;
    args.nChunks      = chunks.size();
    args.totalFrames  = sum;
    args.chunks       = impl_->deviceChunks;
    args.lengths      = impl_->deviceInput;
    args.frameOffsets = impl_->deviceInput + batch;
    args.active[0]    = impl_->deviceInput + 2 * batch;

    cudaStream_t const stream = impl_->resources.stream;
    check(cudaMemcpyAsync(impl_->deviceInput, impl_->hostInput, 3 * batch * sizeof(int), cudaMemcpyHostToDevice, stream), "copy of the input");
    check(cudaMemcpyAsync(impl_->deviceChunks, impl_->hostChunks, chunks.size() * sizeof(InputChunk), cudaMemcpyHostToDevice, stream), "copy of the chunks");
    check(cudaMemsetAsync(args.control, 0, sizeof(Control), stream), "memset");
    check(cudaMemsetAsync(args.nLabels, 0, batch * sizeof(int), stream), "memset");
    impl_->resources.launch(&args);
    check(cudaMemcpyAsync(impl_->hostNLabels, args.nLabels, batch * sizeof(int), cudaMemcpyDeviceToHost, stream), "copy of the number of labels");
    check(cudaMemcpyAsync(impl_->hostLabels, args.labels, batch * MAX_POSITIONS * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "copy of the labels");
    check(cudaStreamSynchronize(stream), "search");
    std::vector<std::vector<uint32_t>> labels(batch);
    for (size_t i = 0; i < batch; ++i) {
        uint16_t const* const begin = impl_->hostLabels + i * MAX_POSITIONS;
        labels[i].assign(begin, begin + impl_->hostNLabels[i]);
    }
    return labels;
}

}  // namespace CohereTranscribe2GreedyEnOfflineV1
}  // namespace Search
