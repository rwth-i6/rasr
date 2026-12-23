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
#ifndef CUDA_SEARCH_BUILDING_BLOCKS_CUH
#define CUDA_SEARCH_BUILDING_BLOCKS_CUH

#include <algorithm>

#include <cuda_fp16.h>

#include "InputChunk.hh"

/*
 * Parts for kernels that run a whole search in one launch, in which all blocks are resident at the same time
 * (`cudaLaunchCooperativeKernel`) and work together, separated by `barrier`:
 * a barrier between all blocks, and matrix products in half precision on the tensor cores that are split into `tile`s.
 *
 * Released kernels use these functions. A change must not alter their results, see the documentation of `CudaSearch`.
 *
 * Memory that a kernel changes must not be read through the L1 cache, which isn't coherent between the blocks. Use
 * `__ldcg` or `copyAsync` for it.
 *
 * Needs compute capability 8.0 (Ampere) or higher because of the amount of shared memory. The constants are chosen for the
 * RTX 4090 (compute capability 8.9).
 */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "The search kernels need compute capability 8.0 or higher, see CMAKE_CUDA_ARCHITECTURES"
#endif

namespace Search {
namespace CudaKernel {

constexpr int WARPS      = 8;
constexpr int THREADS    = 32 * WARPS;
constexpr int CHUNK      = 64;  // Columns of the inner dimension that are loaded at once
constexpr int STAGES     = 2;   // Chunks in shared memory: one is loaded while the other one is used
constexpr int ROW_BLOCKS = 4;   // Of 16 rows, maximum per warp
constexpr int COL_BLOCKS = 5;   // Of 8 columns, maximum per warp
constexpr int MAX_ROWS   = 256;

constexpr size_t SHARED_BYTES = 98 * 1024;
constexpr size_t TILE_BYTES   = SHARED_BYTES - MAX_ROWS * 8;  // Without the row ids

// Split of a matrix product into rowTiles x colTiles tiles, and of a tile into the parts of the warps
struct Plan {
    int rowTiles, colTiles, colWarps;
};

using u64 = unsigned long long;

struct BarrierState {
    unsigned arrived;
    unsigned generation;
};

__device__ __forceinline__ int nBlocks() {
    return gridDim.x;
}

// Wait for all blocks. The last one runs `serial` before the others continue.
template<class F>
__device__ __forceinline__ void barrier(BarrierState* state, unsigned& generation, F const& serial) {
    __threadfence();
    __syncthreads();
    ++generation;
    if (threadIdx.x == 0) {
        if (atomicAdd(&state->arrived, 1u) == nBlocks() - 1u) {
            __threadfence();
            serial();
            state->arrived = 0;
            __threadfence();
            *const_cast<unsigned volatile*>(&state->generation) = generation;
        }
        else {
            while (*const_cast<unsigned volatile*>(&state->generation) != generation) {
            }
        }
    }
    __syncthreads();
    __threadfence();
}

__device__ __forceinline__ void copyAsync(void* shared, void const* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(shared)), "l"(global));
}

__device__ __forceinline__ void commitGroup() {
    asm volatile("cp.async.commit_group;");
}

template<int N>
__device__ __forceinline__ void waitGroup() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void loadMatrix(unsigned (&r)[4], half const* shared) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(shared)));
}

// c += a * b for a fragment of 16 x 8 values. GeForce GPUs are 2.5 times faster with half than with float sums.
__device__ __forceinline__ void multiplyAdd(unsigned (&c)[2], unsigned const (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Copy 8 float values and convert them
__device__ __forceinline__ void loadAsHalf(half* dst, float const* src) {
    float4 const* p = reinterpret_cast<float4 const*>(src);
    float4 const  x = p[0], y = p[1];
    half2*        d = reinterpret_cast<half2*>(dst);
    d[0]            = __floats2half2_rn(x.x, x.y);
    d[1]            = __floats2half2_rn(x.z, x.w);
    d[2]            = __floats2half2_rn(y.x, y.y);
    d[3]            = __floats2half2_rn(y.z, y.w);
}

__device__ __forceinline__ float const* loadPointer(float const* const* p) {
    return reinterpret_cast<float const*>(__ldcg(reinterpret_cast<u64 const*>(p)));
}

// Set `frames` to the encoder states of all frames, which have `dim` values. Needs a barrier afterwards.
__device__ __forceinline__ void findFrames(float const** frames, InputChunk const* chunks, int nChunks, int dim) {
    for (int i = blockIdx.x; i < nChunks; i += nBlocks()) {
        InputChunk const chunk = chunks[i];
        for (int t = threadIdx.x; t < chunk.nFrames; t += THREADS) {
            frames[chunk.firstFrame + t] = chunk.data + size_t(t) * dim;
        }
    }
}

__device__ __forceinline__ float warpSum(float x) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        x += __shfl_xor_sync(~0u, x, offset);
    }
    return x;
}

__device__ __forceinline__ float warpMax(float x) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        x = max(x, __shfl_xor_sync(~0u, x, offset));
    }
    return x;
}

// Order-preserving, the lowest label wins among equal scores
__device__ __forceinline__ u64 scoreKey(float score, unsigned label) {
    unsigned bits = __float_as_uint(score);
    bits          = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
    return (u64(bits) << 32) | (0xffffffffu - label);
}

__device__ __forceinline__ unsigned keyLabel(u64 key) {
    return 0xffffffffu - unsigned(key);
}

// Part `i` of `n` equal parts of `total`
__host__ __device__ __forceinline__ int split(int total, int i, int n) {
    return static_cast<long long>(total) * i / n;
}

struct Tile {
    int row0, nRows;  // Of the product
    int col0, nCols;
    int warpRow, warpRows;  // First row of this warp in the tile, blocks of 16 rows
    int warpCol, warpCols;  // First column of this warp in the tile, blocks of 8 columns
    int group, inGroup;     // Position of the thread in the fragments
};

typedef float Accumulator[ROW_BLOCKS][COL_BLOCKS][4];

/*
 * Position of the 8 values from column `k` of a row in the shared memory of a chunk. A row is as long as all memory banks
 * together, so without the permutation the 8 rows that a warp loads at once would be in the same banks.
 */
static_assert(CHUNK == 64);
__device__ __forceinline__ int chunkIndex(int row, int k) {
    return row * CHUNK + (k ^ (row & 7) * 8);
}

// Add the product of one chunk. `a` and `b` are the parts of this warp.
template<int M, int N>
__device__ __forceinline__ void multiplyChunk(Accumulator& acc, half const* a, half const* b) {
    int const lane = threadIdx.x & 31;
    int const row = lane & 7, second = (lane >> 3) & 1, upper = lane >> 4;
    // Half precision within a chunk, float for the sum of the chunks
    unsigned partial[M][N][2] = {};
#pragma unroll
    for (int k = 0; k < CHUNK; k += 16) {
        // All operands first, so that the products don't have to wait for them one by one
        unsigned x[M][4], y[(N + 1) / 2][4];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            loadMatrix(x[m], a + chunkIndex(m * 16 + second * 8 + row, k + upper * 8));
        }
#pragma unroll
        for (int n = 0; n < (N + 1) / 2; ++n) {
            // The last pair can be incomplete, its second half is not used then
            int const block = n * 2 + upper < N ? n * 2 + upper : n * 2;
            loadMatrix(y[n], b + chunkIndex(block * 8 + row, k + second * 8));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                multiplyAdd(partial[m][n], x[m], y[n >> 1][(n & 1) * 2], y[n >> 1][(n & 1) * 2 + 1]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float2 const sum = __half22float2(*reinterpret_cast<half2*>(&partial[m][n][i]));
                acc[m][n][i * 2] += sum.x;
                acc[m][n][i * 2 + 1] += sum.y;
            }
        }
    }
}

// Call `f` with the numbers of blocks as template arguments. They are 0 for a warp without a part of the tile.
template<int M = ROW_BLOCKS, int N = COL_BLOCKS, class F>
__device__ __forceinline__ void withSizes(int rowBlocks, int colBlocks, F const& f) {
    if (rowBlocks == 0 or colBlocks == 0) {
        f.template operator()<0, 0>();
    }
    else if (rowBlocks < M) {
        if constexpr (M > 1) {
            withSizes<M - 1, N>(rowBlocks, colBlocks, f);
        }
    }
    else if (colBlocks < N) {
        if constexpr (N > 1) {
            withSizes<M, N - 1>(rowBlocks, colBlocks, f);
        }
    }
    else {
        f.template operator()<M, N>();
    }
}

/*
 * Tile `index` of the product A * W^T, where A has `nRows` rows given by `op`, and W `colBlocks` * 8 rows.
 * `op.rowId` identifies a row of the tile for `op.load`, which brings a part of a row of A into shared memory.
 * `op.finish` gets the result. It can use the shared memory up to `TILE_BYTES`.
 */
template<int INNER, class Args, class Op>
__device__ __forceinline__ void tile(Args const& args, char* shared, Op const& op, half const* weights, int nRows, int colBlocks, Plan plan, int index) {
    int const  tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const  rowTile = index / plan.colTiles, colTile = index % plan.colTiles;
    int const  rowBlocks = (nRows + 15) / 16;
    int const  rowBegin = split(rowBlocks, rowTile, plan.rowTiles), rowEnd = split(rowBlocks, rowTile + 1, plan.rowTiles);
    int const  colBegin = split(colBlocks, colTile, plan.colTiles), colEnd = split(colBlocks, colTile + 1, plan.colTiles);
    int const  rowWarps = WARPS / plan.colWarps;
    int const  warpRow = split(rowEnd - rowBegin, warp / plan.colWarps, rowWarps), warpRowEnd = split(rowEnd - rowBegin, warp / plan.colWarps + 1, rowWarps);
    int const  warpCol = split(colEnd - colBegin, warp % plan.colWarps, plan.colWarps), warpColEnd = split(colEnd - colBegin, warp % plan.colWarps + 1, plan.colWarps);
    Tile const t{rowBegin * 16, min(rowEnd * 16, nRows) - rowBegin * 16, colBegin * 8, (colEnd - colBegin) * 8,
                 warpRow * 16, warpRowEnd - warpRow, warpCol * 8, warpColEnd - warpCol, lane >> 2, lane & 3};

    typedef typename Op::RowId RowId;
    static_assert(sizeof(RowId) * MAX_ROWS <= SHARED_BYTES - TILE_BYTES);
    RowId* const rowIds = reinterpret_cast<RowId*>(shared + TILE_BYTES);
    if (tid < t.nRows) {
        rowIds[tid] = op.rowId(args, t.row0 + tid);
    }
    __syncthreads();

    int const  stageRows = (rowEnd - rowBegin) * 16 + t.nCols;
    auto const stage     = [&](int chunk) { return reinterpret_cast<half*>(shared) + chunk % STAGES * stageRows * CHUNK; };
    auto const load      = [&](int chunk) {
        half* const a = stage(chunk);
        half* const b = a + (rowEnd - rowBegin) * 16 * CHUNK;
        for (int i = tid; i < t.nCols * CHUNK / 8; i += THREADS) {
            int const n = i / (CHUNK / 8), k = i % (CHUNK / 8) * 8;
            copyAsync(b + chunkIndex(n, k), weights + size_t(t.col0 + n) * INNER + chunk * CHUNK + k);
        }
        for (int i = tid; i < t.nRows * CHUNK / 8; i += THREADS) {
            int const m = i / (CHUNK / 8), k = i % (CHUNK / 8) * 8;
            op.load(args, a + chunkIndex(m, k), rowIds[m], chunk * CHUNK + k);
        }
        commitGroup();
    };

    constexpr int CHUNKS = INNER / CHUNK;
    Accumulator   acc    = {};
#pragma unroll
    for (int chunk = 0; chunk < STAGES - 1; ++chunk) {
        load(chunk);
    }
    // One loop for each size instead of a selection in each chunk, which takes as long as the products of a small tile
    withSizes(t.warpRows, t.warpCols, [&]<int M, int N>() {
        for (int chunk = 0; chunk < CHUNKS; ++chunk) {
            if (chunk + STAGES - 1 < CHUNKS) {
                load(chunk + STAGES - 1);
                waitGroup<STAGES - 1>();
            }
            else {
                waitGroup<0>();
            }
            __syncthreads();
            if constexpr (M > 0) {
                multiplyChunk<M, N>(acc, stage(chunk) + t.warpRow * CHUNK, stage(chunk) + ((rowEnd - rowBegin) * 16 + t.warpCol) * CHUNK);
            }
            __syncthreads();  // The next load overwrites this stage
        }
    });
    op.finish(args, shared, rowIds, acc, t);
    __syncthreads();
}

// The rows `r` of this thread. Unrolled, because an accumulator with a dynamic index would be put into local memory.
#define FOR_ROWS                                           \
    _Pragma("unroll") for (int m = 0; m < ROW_BLOCKS; ++m) \
            _Pragma("unroll") for (int half16 = 0; half16 < 2; ++half16) if (int const r = t.warpRow + m * 16 + half16 * 8 + t.group; m < t.warpRows and r < t.nRows)

// The columns `c` of the product and `c + 1` of this thread
#define FOR_COLS \
    _Pragma("unroll") for (int n = 0; n < COL_BLOCKS; ++n) if (int const c = t.col0 + t.warpCol + n * 8 + t.inGroup * 2; n < t.warpCols)

// Update the `scoreKey` of the best column of each row of a tile, for products whose tiles share rows. `score(sum, column)`
// returns the score of a column.
template<class Score>
__device__ __forceinline__ void updateBest(u64* best, char* shared, Accumulator& acc, Tile const& t, Score const& score) {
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
                u64 key = 0;
                FOR_COLS {
                    key = max(key, scoreKey(score(acc[m][n][half16 * 2], c), c));
                    key = max(key, scoreKey(score(acc[m][n][half16 * 2 + 1], c + 1), c + 1));
                }
                key         = max(key, __shfl_xor_sync(~0u, key, 1));
                key         = max(key, __shfl_xor_sync(~0u, key, 2));
                int const r = t.warpRow + m * 16 + half16 * 8 + t.group;
                if (t.inGroup == 0 and r < t.nRows) {
                    atomicMax(tileBest + r, key);
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < t.nRows) {
        atomicMax(best + threadIdx.x, tileBest[threadIdx.x]);
    }
}

// Best split for `rowBlocks` * 16 rows and `colBlocks` * 8 columns, from estimated cycles for loading and computing
inline Plan makePlan(int rowBlocks, int colBlocks, int inner, int blocks) {
    double const bytesPerCycle = 12.6, macsPerCycle = 400, overhead = 3000;  // Per block, measured on an RTX 4090
    Plan         best{};
    double       bestCost = 1e30;
    auto         ceil     = [](int a, int b) { return (a + b - 1) / b; };
    for (int rowTiles = 1; rowTiles <= rowBlocks; ++rowTiles) {
        int const rows = ceil(rowBlocks, rowTiles) * 16;
        for (int colTiles = 1; colTiles <= colBlocks; ++colTiles) {
            int const cols = ceil(colBlocks, colTiles) * 8;
            if (rows > MAX_ROWS or size_t(rows + cols) * CHUNK * 2 * STAGES > TILE_BYTES or size_t(rows) * cols * 4 > TILE_BYTES) {
                continue;
            }
            for (int colWarps = 1; colWarps <= WARPS; colWarps *= 2) {
                int const warpRows = ceil(rows / 16, WARPS / colWarps), warpCols = ceil(cols / 8, colWarps);
                if (warpRows > ROW_BLOCKS or warpCols > COL_BLOCKS) {
                    continue;
                }
                double const load    = (rows + cols) * inner * 2 / bytesPerCycle;
                double const compute = double(warpRows * 16) * (warpCols * 8) * WARPS * inner / macsPerCycle;
                double const cost    = ceil(rowTiles * colTiles, blocks) * (std::max(load, compute) + 0.3 * std::min(load, compute) + overhead);
                if (cost < bestCost) {
                    bestCost = cost;
                    best     = {rowTiles, colTiles, colWarps};
                }
            }
        }
    }
    return best;
}

}  // namespace CudaKernel
}  // namespace Search

#endif  // CUDA_SEARCH_BUILDING_BLOCKS_CUH
