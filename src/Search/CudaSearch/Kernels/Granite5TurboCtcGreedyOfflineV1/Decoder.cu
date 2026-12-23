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
 * The kernel computes the output layer for all frames of the batch, as one matrix product without the padding of the
 * segments, and keeps only the best label of each frame. The scores are never written to global memory.
 *
 * It works in rounds of one row of tiles per block. Each round first converts its frames to half precision, since every
 * frame is loaded by all `COL_TILES` tiles of its row. The converted frames of a round and the weights fit into the L2
 * cache of the RTX 4090 together.
 */
namespace Search {
namespace Granite5TurboCtcGreedyOfflineV1 {
namespace {

using namespace CudaKernel;

// All tiles have `TILE_ROWS` frames and up to 160 labels, for which loading and computing take about the same time. Blocks with
// the same frames run at the same time, so that these come from the L2 cache.
constexpr int COL_TILES = (N_LABELS + 159) / 160;
constexpr int COL_WARPS = 4;
constexpr int TILE_ROWS = 128;

struct Args {
    half const*       weight;
    float const*      bias;
    InputChunk const* chunks;
    int               nChunks, nFrames;
    float const**     frames;
    half*             states;  // Of the frames of a round
    u64*              best;    // `scoreKey` of each frame
    uint16_t*         labels;
    BarrierState*     barrier;
};

struct OutputLayer {
    typedef half const* RowId;

    int firstFrame;  // Of the round

    __device__ __forceinline__ RowId rowId(Args const& args, int i) const {
        return args.states + size_t(i) * ENCODER_DIM;
    }
    __device__ __forceinline__ void load(Args const&, half* dst, RowId row, int k) const {
        copyAsync(dst, row + k);
    }
    __device__ __forceinline__ void finish(Args const& args, char* shared, RowId const*, Accumulator& acc, Tile const& t) const {
        // Maxima per warp, then per tile in shared memory, then over all tiles in global memory
        u64* const tileBest = reinterpret_cast<u64*>(shared);
        if (threadIdx.x < t.nRows) {
            tileBest[threadIdx.x] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < ROW_BLOCKS; ++m) {
            if (m < t.warpRows) {
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    u64 best = 0;
                    FOR_COLS {
                        best = max(best, scoreKey(acc[m][n][half16 * 2] + args.bias[c], c));
                        best = max(best, scoreKey(acc[m][n][half16 * 2 + 1] + args.bias[c + 1], c + 1));
                    }
                    best        = max(best, __shfl_xor_sync(~0u, best, 1));
                    best        = max(best, __shfl_xor_sync(~0u, best, 2));
                    int const r = t.warpRow + m * 16 + half16 * 8 + t.group;
                    if (t.inGroup == 0 and r < t.nRows) {
                        atomicMax(tileBest + r, best);
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < t.nRows) {
            atomicMax(args.best + firstFrame + t.row0 + threadIdx.x, tileBest[threadIdx.x]);
        }
    }
};

__global__ void decodeKernel(Args args) {
    extern __shared__ char shared[];
    unsigned               generation = 0;
    int const              block      = blockIdx.x;
    findFrames(args.frames, args.chunks, args.nChunks, ENCODER_DIM);
    barrier(args.barrier, generation, [] {});

    int const roundFrames = nBlocks() * TILE_ROWS;
    for (int first = 0; first < args.nFrames; first += roundFrames) {
        int const nFrames = min(roundFrames, args.nFrames - first);
        for (int i = block; i < nFrames; i += nBlocks()) {
            float const* const source = loadPointer(args.frames + first + i);
            for (int k = threadIdx.x * 8; k < ENCODER_DIM; k += THREADS * 8) {
                loadAsHalf(args.states + size_t(i) * ENCODER_DIM + k, source + k);
            }
        }
        barrier(args.barrier, generation, [] {});

        Plan const plan{(nFrames + TILE_ROWS - 1) / TILE_ROWS, COL_TILES, COL_WARPS};
        for (int i = block; i < plan.rowTiles * plan.colTiles; i += nBlocks()) {
            tile<ENCODER_DIM>(args, shared, OutputLayer{first}, args.weight, nFrames, N_LABELS / 8, plan, i);
        }
        barrier(args.barrier, generation, [] {});
    }

    for (int i = block * THREADS + threadIdx.x; i < args.nFrames; i += nBlocks() * THREADS) {
        args.labels[i] = keyLabel(__ldcg(args.best + i));
    }
}

}  // namespace

struct Decoder::Impl {
    Args        args{};
    Resources   resources;
    InputChunk *hostChunks, *deviceChunks;
    uint16_t*   hostLabels;

    Impl(float const* weight, float const* bias, int maxFrames)
            : resources(reinterpret_cast<void const*>(decodeKernel)) {
        args.weight  = resources.uploadMatrix({{weight, N_LABELS}}, ENCODER_DIM);
        args.bias    = resources.upload(std::vector<float>(bias, bias + N_LABELS));
        args.frames  = resources.device<float const*>(maxFrames);
        args.states  = resources.device<half>(size_t(resources.blocks()) * TILE_ROWS * ENCODER_DIM);
        args.best    = resources.device<u64>(maxFrames);
        args.labels  = resources.device<uint16_t>(maxFrames);
        args.barrier = resources.device<BarrierState>(1);
        // Each chunk has at least one frame
        deviceChunks = resources.device<InputChunk>(maxFrames);
        hostChunks   = resources.host<InputChunk>(maxFrames);
        hostLabels   = resources.host<uint16_t>(maxFrames);
    }
};

Decoder::Decoder(float const* weight, float const* bias, int maxFrames)
        : impl_(new Impl(weight, bias, maxFrames)) {}

Decoder::~Decoder() {
    delete impl_;
}

uint16_t const* Decoder::decode(std::vector<InputChunk> const& chunks, int nFrames) {
    Args args    = impl_->args;
    args.chunks  = impl_->deviceChunks;
    args.nChunks = chunks.size();
    args.nFrames = nFrames;
    std::copy(chunks.begin(), chunks.end(), impl_->hostChunks);

    cudaStream_t const stream = impl_->resources.stream;
    check(cudaMemcpyAsync(impl_->deviceChunks, impl_->hostChunks, chunks.size() * sizeof(InputChunk), cudaMemcpyHostToDevice, stream), "copy of the chunks");
    check(cudaMemsetAsync(args.best, 0, nFrames * sizeof(u64), stream), "memset");
    check(cudaMemsetAsync(args.barrier, 0, sizeof(BarrierState), stream), "memset");
    impl_->resources.launch(&args);
    check(cudaMemcpyAsync(impl_->hostLabels, args.labels, nFrames * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "copy of the labels");
    check(cudaStreamSynchronize(stream), "search");
    return impl_->hostLabels;
}

}  // namespace Granite5TurboCtcGreedyOfflineV1
}  // namespace Search
