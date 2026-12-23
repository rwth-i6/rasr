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

#include "../BuildingBlocks.cuh"
#include "../Resources.cuh"

/*
 * All blocks of the kernel work through the phases of each round together, separated by barriers:
 *   decide:  take label and duration of the last joint, advance the time, compute the first LSTM layer for new labels
 *   lstm:    second LSTM layer, and the recurrent product of the first layer for its next step
 *   predict: projection of the LSTM output, and the recurrent product of the second layer for its next step
 *   joint:   output layer and argmax for all active segments
 * Finished segments drop out, and segments with a blank only take part in the joint.
 */
namespace Search {
namespace ParakeetTdtV2GreedyOfflineV1 {
namespace {

using namespace CudaKernel;

constexpr int H     = HIDDEN;
constexpr int GATES = 4 * H;
constexpr int ENC   = ENCODER_DIM;
constexpr int BLANK = N_LABELS;
constexpr int N_OUT = N_LABELS + 1 + N_DURATIONS;

// Matrix products that are computed together because they have the same input: number of blocks of 8 columns
constexpr int LSTM_COLS    = 2 * GATES / 8;    // Input part of layer 2, recurrent part of layer 1
constexpr int PREDICT_COLS = (GATES + H) / 8;  // Recurrent part of layer 2, projection of the prediction network
constexpr int JOINT_COLS   = (N_OUT + 7) / 8;
constexpr int ENC_COLS     = H / 8;

struct Control {
    BarrierState barrier;
    int          nActive, nNext, nTokens;
    int          list;  // Which of the two lists of active segments is the current one
};

struct Args {
    // Weights. The gates of each LSTM cell are next to each other
    half const * lstm, *predict, *joint, *enc;
    float const* firstLayer;  // Input part of the first layer for each label, including the bias
    float const *bias2, *predBias, *encBias, *outBias;
    // Input
    InputChunk const* chunks;
    int const *       lengths, *frameOffsets;
    int               nChunks, batch, totalFrames, maxLabels;
    // State per segment
    half * h1, *h2, *predOut;
    float *c1, *c2, *cache1, *cache2;
    int *  time, *nLabels, *sameFrame;
    u64 *  bestLabel, *bestDuration;
    // Work lists and buffers
    int *         active[2], *tokens;
    half*         frames;       // Projected encoder states
    float const** frameSource;  // Encoder state for each of them
    uint32_t *    labels, *packed;
    int*          labelOffsets;
    Control*      control;
    // For each number of blocks of 16 rows
    Plan const *lstmPlan, *predictPlan, *jointPlan;
    Plan        encPlan;
};

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float4 add(float4 x, float4 y) {
    return make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}

// `gates`: sums of the input, forget, cell and output gate. Updates the cell state and returns the output.
__device__ __forceinline__ float lstmCell(float4 gates, float& state) {
    state = sigmoid(gates.y) * state + sigmoid(gates.x) * tanhf(gates.z);
    return sigmoid(gates.w) * tanhf(state);
}

struct TokenRows {
    typedef int RowId;

    __device__ __forceinline__ int rowId(Args const& args, int i) const {
        return __ldcg(args.tokens + i);
    }
};

// Input part of the second LSTM layer, which is then complete, and recurrent part of the first layer for its next step
struct Lstm : TokenRows {
    __device__ __forceinline__ void load(Args const& args, half* dst, int row, int k) const {
        copyAsync(dst, args.h1 + size_t(row) * H + k);
    }
    __device__ __forceinline__ void finish(Args const& args, char* shared, int const* rowIds, Accumulator& acc, Tile const& t) const {
        // The gates of a cell are spread over the threads, therefore exchange them in shared memory
        int const layer2Cols = min(t.nCols, max(GATES - t.col0, 0));
        float*    gates      = reinterpret_cast<float*>(shared);
        FOR_ROWS {
            FOR_COLS {
                float2 const x = make_float2(acc[m][n][half16 * 2], acc[m][n][half16 * 2 + 1]);
                if (c < GATES) {
                    *reinterpret_cast<float2*>(gates + r * layer2Cols + c - t.col0) = x;
                }
                else {
                    *reinterpret_cast<float2*>(args.cache1 + size_t(rowIds[r]) * GATES + c - GATES) = x;
                }
            }
        }
        __syncthreads();
        // Two cells at once. Several loads at the same time, since they take long.
        constexpr int PARALLEL = 4;
        int const     perRow   = layer2Cols / 8;
        int const     total    = t.nRows * perRow;
        for (int i = threadIdx.x; i < total; i += PARALLEL * THREADS) {
            float4 x[PARALLEL][2];
            float2 state[PARALLEL];
#pragma unroll
            for (int j = 0; j < PARALLEL; ++j) {
                if (int const item = i + j * THREADS; item < total) {
                    size_t const  row = rowIds[item / perRow];
                    int const     col = t.col0 + item % perRow * 8;
                    float4 const* src = reinterpret_cast<float4 const*>(args.cache2 + row * GATES + col);
                    x[j][0]           = __ldcg(src);
                    x[j][1]           = __ldcg(src + 1);
                    state[j]          = __ldcg(reinterpret_cast<float2 const*>(args.c2 + row * H + col / 4));
                }
            }
#pragma unroll
            for (int j = 0; j < PARALLEL; ++j) {
                if (int const item = i + j * THREADS; item < total) {
                    size_t const  row  = rowIds[item / perRow];
                    int const     col  = t.col0 + item % perRow * 8;
                    float4 const* sum  = reinterpret_cast<float4 const*>(gates + item * 8);
                    float4 const* bias = reinterpret_cast<float4 const*>(args.bias2 + col);
                    float2        out;
                    out.x                                                   = lstmCell(add(add(sum[0], x[j][0]), bias[0]), state[j].x);
                    out.y                                                   = lstmCell(add(add(sum[1], x[j][1]), bias[1]), state[j].y);
                    *reinterpret_cast<float2*>(args.c2 + row * H + col / 4) = state[j];
                    *reinterpret_cast<half2*>(args.h2 + row * H + col / 4)  = __floats2half2_rn(out.x, out.y);
                }
            }
        }
    }
};

// Recurrent part of the second LSTM layer for its next step, and projection of the output
struct Predict : TokenRows {
    __device__ __forceinline__ void load(Args const& args, half* dst, int row, int k) const {
        copyAsync(dst, args.h2 + size_t(row) * H + k);
    }
    __device__ __forceinline__ void finish(Args const& args, char*, int const* rowIds, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                float const x = acc[m][n][half16 * 2], y = acc[m][n][half16 * 2 + 1];
                if (c < GATES) {
                    *reinterpret_cast<float2*>(args.cache2 + size_t(rowIds[r]) * GATES + c) = make_float2(x, y);
                }
                else {
                    int const p                                                         = c - GATES;
                    *reinterpret_cast<half2*>(args.predOut + size_t(rowIds[r]) * H + p) = __floats2half2_rn(x + args.predBias[p], y + args.predBias[p + 1]);
                }
            }
        }
    }
};

struct EncoderProjection {
    typedef float const* RowId;

    __device__ __forceinline__ RowId rowId(Args const& args, int i) const {
        return loadPointer(args.frameSource + i);
    }
    __device__ __forceinline__ void load(Args const&, half* dst, RowId row, int k) const {
        loadAsHalf(dst, row + k);
    }
    __device__ __forceinline__ void finish(Args const& args, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                *reinterpret_cast<half2*>(args.frames + size_t(t.row0 + r) * H + c) =
                        __floats2half2_rn(acc[m][n][half16 * 2] + args.encBias[c], acc[m][n][half16 * 2 + 1] + args.encBias[c + 1]);
            }
        }
    }
};

struct Joint {
    typedef int RowId;

    int list;

    __device__ __forceinline__ int rowId(Args const& args, int i) const {
        return __ldcg(args.active[list] + i);
    }
    __device__ __forceinline__ void load(Args const& args, half* dst, int row, int k) const {
        int const   frame = args.frameOffsets[row] + __ldcg(args.time + row);
        uint4 const e     = __ldcg(reinterpret_cast<uint4 const*>(args.frames + size_t(frame) * H + k));
        uint4 const p     = __ldcg(reinterpret_cast<uint4 const*>(args.predOut + size_t(row) * H + k));
        auto        relu  = [](unsigned x, unsigned y) {
            half2 const sum = __hadd2(*reinterpret_cast<half2*>(&x), *reinterpret_cast<half2*>(&y));
            half2 const max = __hmax2(sum, __float2half2_rn(0.0f));
            return *reinterpret_cast<unsigned const*>(&max);
        };
        *reinterpret_cast<uint4*>(dst) = make_uint4(relu(e.x, p.x), relu(e.y, p.y), relu(e.z, p.z), relu(e.w, p.w));
    }
    __device__ __forceinline__ void finish(Args const& args, char* shared, int const* rowIds, Accumulator& acc, Tile const& t) const {
        // Maxima per warp, then per tile in shared memory, then over all tiles in global memory
        u64* const bestLabel    = reinterpret_cast<u64*>(shared);
        u64* const bestDuration = bestLabel + MAX_ROWS;
        if (threadIdx.x < t.nRows) {
            bestLabel[threadIdx.x] = bestDuration[threadIdx.x] = 0;
        }
        __syncthreads();
        bool const hasDurations = t.col0 + t.warpCol + t.warpCols * 8 > BLANK + 1;
#pragma unroll
        for (int m = 0; m < ROW_BLOCKS; ++m) {
            if (m < t.warpRows) {
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    u64 label = 0, duration = 0;
                    FOR_COLS {
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            float const score = acc[m][n][half16 * 2 + i] + args.outBias[c + i];
                            if (c + i <= BLANK) {
                                label = max(label, scoreKey(score, c + i));
                            }
                            else if (c + i < N_OUT) {
                                duration = max(duration, scoreKey(score, c + i - BLANK - 1));
                            }
                        }
                    }
                    label = max(label, __shfl_xor_sync(~0u, label, 1));
                    label = max(label, __shfl_xor_sync(~0u, label, 2));
                    if (hasDurations) {
                        duration = max(duration, __shfl_xor_sync(~0u, duration, 1));
                        duration = max(duration, __shfl_xor_sync(~0u, duration, 2));
                    }
                    int const r = t.warpRow + m * 16 + half16 * 8 + t.group;
                    if (t.inGroup == 0 and r < t.nRows) {
                        if (label) {
                            atomicMax(bestLabel + r, label);
                        }
                        if (duration) {
                            atomicMax(bestDuration + r, duration);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (int const r = threadIdx.x; r < t.nRows) {
            if (bestLabel[r]) {
                atomicMax(args.bestLabel + rowIds[r], bestLabel[r]);
            }
            if (bestDuration[r]) {
                atomicMax(args.bestDuration + rowIds[r], bestDuration[r]);
            }
        }
    }
};

/*
 * Decide on a segment after a joint, or start it with the first step of the prediction network.
 * Returns the label that the prediction network has to process next, or -1.
 */
__device__ __forceinline__ int decide(Args const& args, int segment, int nextList, bool first) {
    if (first) {
        args.active[nextList][atomicAdd(&args.control->nNext, 1)] = segment;
        args.tokens[atomicAdd(&args.control->nTokens, 1)]         = segment;
        return BLANK;  // Start of sentence
    }
    int const best     = keyLabel(__ldcg(args.bestLabel + segment));
    int const duration = keyLabel(__ldcg(args.bestDuration + segment));
    int       time     = __ldcg(args.time + segment);
    int       count    = 0;  // Labels in the current frame
    if (best == BLANK) {
        time += max(duration, 1);
    }
    else {
        int const n = __ldcg(args.nLabels + segment);
        // Can't overflow, there is space for MAX_SYMBOLS labels in every frame
        args.labels[size_t(segment) * args.maxLabels + n] = unsigned(best) << 16 | time;
        args.nLabels[segment]                             = n + 1;
        time += duration;
        if (duration == 0) {
            count = __ldcg(args.sameFrame + segment) + 1;
            if (count >= MAX_SYMBOLS) {
                ++time;
                count = 0;
            }
        }
    }
    args.sameFrame[segment]    = count;
    args.time[segment]         = time;
    args.bestLabel[segment]    = 0;
    args.bestDuration[segment] = 0;
    if (time >= args.lengths[segment]) {
        return -1;
    }
    args.active[nextList][atomicAdd(&args.control->nNext, 1)] = segment;
    if (best == BLANK) {
        return -1;
    }
    args.tokens[atomicAdd(&args.control->nTokens, 1)] = segment;
    return best;
}

// Decide on all active segments of this block and compute the first LSTM layer, whose matrix products are known already
__device__ __forceinline__ void decideAll(Args const& args, char* shared, int list, int nActive, bool first) {
    int const tid     = threadIdx.x;
    int const mine    = (nActive - int(blockIdx.x) + nBlocks() - 1) / nBlocks();
    int2*     tokens  = reinterpret_cast<int2*>(shared);  // Segment and label
    int*      nTokens = reinterpret_cast<int*>(shared + TILE_BYTES);
    if (tid == 0) {
        *nTokens = 0;
    }
    __syncthreads();
    for (int i = tid; i < mine; i += THREADS) {
        int const index   = i * nBlocks() + blockIdx.x;
        int const segment = first ? index : __ldcg(args.active[list] + index);
        if (first and args.lengths[segment] == 0) {
            continue;
        }
        if (int const label = decide(args, segment, 1 - list, first); label >= 0) {
            tokens[atomicAdd(nTokens, 1)] = make_int2(segment, label);
        }
    }
    __syncthreads();
    int const total = *nTokens * (H / 2);
    for (int i = tid; i < total; i += THREADS) {
        int2 const    token  = tokens[i / (H / 2)];
        int const     cell   = i % (H / 2) * 2;
        float4 const* input  = reinterpret_cast<float4 const*>(args.firstLayer + size_t(token.y) * GATES + cell * 4);
        float4 const* cached = reinterpret_cast<float4 const*>(args.cache1 + size_t(token.x) * GATES + cell * 4);
        float2*       cPtr   = reinterpret_cast<float2*>(args.c1 + size_t(token.x) * H + cell);
        float4 const  x0 = input[0], x1 = input[1], y0 = __ldcg(cached), y1 = __ldcg(cached + 1);
        float2        c                                                 = __ldcg(cPtr);
        float const   h0                                                = lstmCell(add(x0, y0), c.x);
        float const   h1                                                = lstmCell(add(x1, y1), c.y);
        *cPtr                                                           = c;
        *reinterpret_cast<half2*>(args.h1 + size_t(token.x) * H + cell) = __floats2half2_rn(h0, h1);
    }
}

__global__ void decodeKernel(Args args) {
    extern __shared__ char shared[];
    int const              tid = threadIdx.x, block = blockIdx.x;
    Control*               control    = args.control;
    unsigned               generation = 0;
    auto const             nothing    = [] {};

    // Start: rows of the encoder states, empty states
    findFrames(args.frameSource, args.chunks, args.nChunks, ENC);
    for (int segment = block; segment < args.batch; segment += nBlocks()) {
        for (int i = tid; i < GATES / 4; i += THREADS) {
            float4 const zero                                                   = make_float4(0, 0, 0, 0);
            reinterpret_cast<float4*>(args.cache1 + size_t(segment) * GATES)[i] = zero;
            reinterpret_cast<float4*>(args.cache2 + size_t(segment) * GATES)[i] = zero;
            if (i < H / 4) {
                reinterpret_cast<float4*>(args.c1 + size_t(segment) * H)[i] = zero;
                reinterpret_cast<float4*>(args.c2 + size_t(segment) * H)[i] = zero;
            }
        }
        if (tid == 0) {
            args.time[segment] = args.nLabels[segment] = args.sameFrame[segment] = 0;
        }
    }
    barrier(&control->barrier, generation, nothing);
    for (int i = block; i < args.encPlan.rowTiles * args.encPlan.colTiles; i += nBlocks()) {
        tile<ENC>(args, shared, EncoderProjection(), args.enc, args.totalFrames, ENC_COLS, args.encPlan, i);
    }
    barrier(&control->barrier, generation, nothing);

    for (bool first = true;; first = false) {
        int const list    = __ldcg(&control->list);
        int const nActive = first ? args.batch : __ldcg(&control->nActive);
        decideAll(args, shared, list, nActive, first);
        barrier(&control->barrier, generation, [&] {
            control->list    = 1 - list;
            control->nActive = control->nNext;
            control->nNext   = 0;
        });
        int const n = __ldcg(&control->nActive), nTokens = __ldcg(&control->nTokens);
        if (n == 0) {
            break;
        }
        if (nTokens > 0) {
            Plan const plan = args.lstmPlan[(nTokens + 15) / 16];
            for (int i = block; i < plan.rowTiles * plan.colTiles; i += nBlocks()) {
                tile<H>(args, shared, Lstm(), args.lstm, nTokens, LSTM_COLS, plan, i);
            }
            barrier(&control->barrier, generation, nothing);
            Plan const predictPlan = args.predictPlan[(nTokens + 15) / 16];
            for (int i = block; i < predictPlan.rowTiles * predictPlan.colTiles; i += nBlocks()) {
                tile<H>(args, shared, Predict(), args.predict, nTokens, PREDICT_COLS, predictPlan, i);
            }
            barrier(&control->barrier, generation, [&] { control->nTokens = 0; });
        }
        Plan const plan = args.jointPlan[(n + 15) / 16];
        for (int i = block; i < plan.rowTiles * plan.colTiles; i += nBlocks()) {
            tile<H>(args, shared, Joint{1 - list}, args.joint, n, JOINT_COLS, plan, i);
        }
        barrier(&control->barrier, generation, nothing);
    }

    // Pack the labels, so that only they have to be copied to the host
    if (block == 0 and tid == 0) {
        int sum = 0;
        for (int i = 0; i < args.batch; ++i) {
            args.labelOffsets[i] = sum;
            sum += __ldcg(args.nLabels + i);
        }
        args.labelOffsets[args.batch] = sum;
    }
    barrier(&control->barrier, generation, nothing);
    for (int segment = block; segment < args.batch; segment += nBlocks()) {
        int const begin = __ldcg(args.labelOffsets + segment), end = __ldcg(args.labelOffsets + segment + 1);
        for (int i = tid; i < end - begin; i += THREADS) {
            args.packed[begin + i] = __ldcg(args.labels + size_t(segment) * args.maxLabels + i);
        }
    }
}

}  // namespace

struct Decoder::Impl {
    Args        args{};
    Resources   resources;
    int *       hostInput, *deviceInput;  // Lengths, frame offsets
    InputChunk *hostChunks, *deviceChunks;
    int*        hostOffsets;
    uint32_t*   hostLabels;

    Impl(Weights const& weights, int maxSegments, int maxSegmentFrames);
};

Decoder::Impl::Impl(Weights const& w, int maxSegments, int maxSegmentFrames)
        : resources(reinterpret_cast<void const*>(decodeKernel)) {
    auto      gate      = [](int col) { return col % 4 * H + col / 4; };
    auto      lstmRow   = [&](int row, int nRows) { return nRows == GATES ? gate(row) : row; };
    Args&     a         = args;
    int const maxLabels = maxSegmentFrames * MAX_SYMBOLS;
    int const maxFrames = maxSegments * maxSegmentFrames;
    a.lstm              = resources.uploadMatrix({{w.ih2, GATES}, {w.hh1, GATES}}, H, lstmRow);
    a.predict           = resources.uploadMatrix({{w.hh2, GATES}, {w.pred, H}}, H, lstmRow);
    a.joint             = resources.uploadMatrix({{w.out, N_OUT}}, H);
    a.enc               = resources.uploadMatrix({{w.enc, H}}, ENC);
    std::vector<float> bias2(GATES), first(size_t(BLANK + 1) * GATES), outBias(JOINT_COLS * 8, 0.0f);
    for (int c = 0; c < GATES; ++c) {
        bias2[c] = w.bias2[gate(c)];
    }
    for (int label = 0; label <= BLANK; ++label) {
        for (int c = 0; c < GATES; ++c) {
            first[size_t(label) * GATES + c] = w.firstLayer[size_t(label) * GATES + gate(c)];
        }
    }
    std::copy(w.outBias, w.outBias + N_OUT, outBias.begin());
    a.bias2      = resources.upload(bias2);
    a.firstLayer = resources.upload(first);
    a.outBias    = resources.upload(outBias);
    a.predBias   = resources.upload(std::vector<float>(w.predBias, w.predBias + H));
    a.encBias    = resources.upload(std::vector<float>(w.encBias, w.encBias + H));
    a.maxLabels  = maxLabels;

    size_t const B = maxSegments;
    a.h1           = resources.device<half>(B * H);
    a.h2           = resources.device<half>(B * H);
    a.predOut      = resources.device<half>(B * H);
    a.c1           = resources.device<float>(B * H);
    a.c2           = resources.device<float>(B * H);
    a.cache1       = resources.device<float>(B * GATES);
    a.cache2       = resources.device<float>(B * GATES);
    a.time         = resources.device<int>(B);
    a.nLabels      = resources.device<int>(B);
    a.sameFrame    = resources.device<int>(B);
    a.bestLabel    = resources.device<u64>(B);
    a.bestDuration = resources.device<u64>(B);
    a.active[0]    = resources.device<int>(B);
    a.active[1]    = resources.device<int>(B);
    a.tokens       = resources.device<int>(B);
    a.frames       = resources.device<half>(size_t(maxFrames) * H);
    a.frameSource  = resources.device<float const*>(maxFrames);
    a.labels       = resources.device<uint32_t>(B * maxLabels);
    a.packed       = resources.device<uint32_t>(B * maxLabels);
    a.labelOffsets = resources.device<int>(B + 1);
    a.control      = resources.device<Control>(1);
    // Each chunk has at least one frame
    deviceInput  = resources.device<int>(2 * B);
    deviceChunks = resources.device<InputChunk>(maxFrames);
    check(cudaMemset(a.bestLabel, 0, B * sizeof(u64)), "memset");
    check(cudaMemset(a.bestDuration, 0, B * sizeof(u64)), "memset");
    hostInput   = resources.host<int>(2 * B);
    hostChunks  = resources.host<InputChunk>(maxFrames);
    hostOffsets = resources.host<int>((B + 1));
    hostLabels  = resources.host<uint32_t>(B * maxLabels);

    a.lstmPlan    = resources.uploadPlans(maxSegments, LSTM_COLS, H);
    a.predictPlan = resources.uploadPlans(maxSegments, PREDICT_COLS, H);
    a.jointPlan   = resources.uploadPlans(maxSegments, JOINT_COLS, H);
}

Decoder::Decoder(Weights const& weights, int maxSegments, int maxSegmentFrames)
        : impl_(new Impl(weights, maxSegments, maxSegmentFrames)) {}

Decoder::~Decoder() {
    delete impl_;
}

std::vector<std::vector<uint32_t>> Decoder::decode(std::vector<InputChunk> const& chunks, std::vector<int> const& lengths) {
    int const batch = lengths.size();
    Args      args  = impl_->args;
    args.batch      = batch;
    args.nChunks    = chunks.size();
    int sum         = 0;
    for (int i = 0; i < batch; ++i) {
        impl_->hostInput[i]         = lengths[i];
        impl_->hostInput[batch + i] = sum;
        sum += lengths[i];
    }
    std::copy(chunks.begin(), chunks.end(), impl_->hostChunks);
    args.totalFrames = sum;
    // There are always many frames, so that only the size of the tiles matters
    args.encPlan      = {(sum + 127) / 128, 4, 4};
    args.chunks       = impl_->deviceChunks;
    args.lengths      = impl_->deviceInput;
    args.frameOffsets = impl_->deviceInput + batch;

    cudaStream_t const stream = impl_->resources.stream;
    check(cudaMemcpyAsync(impl_->deviceInput, impl_->hostInput, 2 * batch * sizeof(int), cudaMemcpyHostToDevice, stream), "copy of the lengths");
    check(cudaMemcpyAsync(impl_->deviceChunks, impl_->hostChunks, chunks.size() * sizeof(InputChunk), cudaMemcpyHostToDevice, stream), "copy of the chunks");
    check(cudaMemsetAsync(args.control, 0, sizeof(Control), stream), "memset");
    impl_->resources.launch(&args);
    check(cudaMemcpyAsync(impl_->hostOffsets, args.labelOffsets, (batch + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream), "copy of the offsets");
    check(cudaStreamSynchronize(stream), "search");
    int const* const offsets = impl_->hostOffsets;
    if (offsets[batch] > 0) {
        check(cudaMemcpyAsync(impl_->hostLabels, args.packed, offsets[batch] * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "copy of the labels");
        check(cudaStreamSynchronize(stream), "copy of the labels");
    }
    std::vector<std::vector<uint32_t>> labels(batch);
    for (int i = 0; i < batch; ++i) {
        labels[i].assign(impl_->hostLabels + offsets[i], impl_->hostLabels + offsets[i + 1]);
    }
    return labels;
}

}  // namespace ParakeetTdtV2GreedyOfflineV1
}  // namespace Search
