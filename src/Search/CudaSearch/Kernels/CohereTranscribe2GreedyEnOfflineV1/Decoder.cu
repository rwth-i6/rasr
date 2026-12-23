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
#include "../TransformerBlocks.cuh"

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
                v = normalizeHead(v, norm, NORM_EPSILON);
            }
            storeQuantized(memory, scales, size_t(part) * totalFrames + firstFrame + t.row0 + r, v);
        }
    }
};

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
        float     query[1][PART];
        loadNormalized(query[0], args.projected + size_t(row) * ATTENTION_IN + warp * HEAD_DIM, args.layers[layer].queryNorm, part);
        rotate(args, query[0], position, part);
#pragma unroll
        for (int k = 0; k < PART; ++k) {
            query[0][k] *= QUERY_SCALE;
        }
        HalfPrecisionRows const rows{cacheRows(args, layer, 0, keyHead, segment), cacheRows(args, layer, 1, keyHead, segment)};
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
        float query[1][PART];
        loadNormalized(query[0], args.projected + size_t(row) * H + warp * HEAD_DIM, args.layers[layer].crossQueryNorm, part);
#pragma unroll
        for (int k = 0; k < PART; ++k) {
            query[0][k] *= QUERY_SCALE;
        }
        size_t const        keys = size_t(layer * 2 * HEADS + warp) * args.totalFrames + first, values = keys + size_t(HEADS) * args.totalFrames;
        QuantizedRows const rows{args.cross + keys * HEAD_DIM, args.cross + values * HEAD_DIM, args.crossScales + keys, args.crossScales + values, 1};
        attend(rows, query, n, weights, frames, args.context + size_t(row) * H + warp * HEAD_DIM);
        __syncthreads();  // The next segment has other buffers
    }
}

// Set the state to the embedding of the new labels
__device__ __noinline__ void embedLabels(Args const& args, Step step, int const* tokens) {
    for (int row = blockIdx.x; row < step.nRows; row += nBlocks()) {
        int const token = step.count > 1 ? args.prompt[row % step.count] : __ldcg(tokens + row);
        loadEmbedding(reinterpret_cast<float4*>(args.x + size_t(row) * H), args.embedding + size_t(token) * H);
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
        auto const     normalizeState = [&](float const* weights) { normalize<H>(args.x, args.input, shared, weights, NORM_EPSILON, nRows); };
        embedLabels(args, step, args.tokens[list]);
        sync();
        normalizeState(args.layers[0].inputNorm);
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
            product<H>(shared, Add{context, args.x, H}, w.selfOut, nRows, H, square);
            sync();
            normalizeState(w.crossNorm);
            sync();
            product<H>(shared, Store{input, args.projected, H}, w.crossQuery, nRows, H, square);
            sync();
            crossAttention(args, shared, layer, step);
            sync();
            product<H>(shared, Add{context, args.x, H}, w.crossOut, nRows, H, square);
            sync();
            normalizeState(w.mlpNorm);
            sync();
            product<H>(shared, GatedUnits{input, args.hidden, FEED_FORWARD}, w.mlpIn, nRows, 2 * FEED_FORWARD, choosePlan(args.mlpInPlan, step, 2 * FEED_FORWARD));
            sync();
            product<FEED_FORWARD>(shared, Add{{args.hidden, FEED_FORWARD}, args.x, H}, w.mlpOut, nRows, H, choosePlan(args.mlpOutPlan, step, H));
            sync();
            normalizeState(layer + 1 < LAYERS ? args.layers[layer + 1].inputNorm : args.outputNorm);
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
        std::vector<float> const units = interleaveRows(weights.at(layer + "mlp.gate_proj"), weights.at(layer + "mlp.up_proj"), H);
        w.mlpIn                        = resources.uploadMatrix({{units.data(), 2 * FEED_FORWARD}}, H);
        w.inputNorm                    = resources.upload(weights.at(layer + "input_layernorm"));
        w.crossNorm                    = resources.upload(weights.at(layer + "post_attention_layernorm"));
        w.mlpNorm                      = resources.upload(weights.at(layer + "final_layernorm"));
        w.queryNorm                    = resources.upload(weights.at(self + "q_norm"));
        w.keyNorm                      = resources.upload(weights.at(self + "k_norm"));
        w.crossQueryNorm               = resources.upload(weights.at(cross + "q_norm"));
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
