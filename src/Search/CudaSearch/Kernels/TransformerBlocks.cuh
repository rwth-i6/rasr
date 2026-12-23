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
#ifndef CUDA_SEARCH_TRANSFORMER_BLOCKS_CUH
#define CUDA_SEARCH_TRANSFORMER_BLOCKS_CUH

#include <vector>

#include "BuildingBlocks.cuh"

/*
 * Parts of transformer decoders for kernels that use `BuildingBlocks.cuh`. The same rules apply: released kernels use these
 * functions, so a change must not alter their results.
 */
namespace Search {
namespace CudaKernel {

constexpr int   HEAD_DIM   = 128;
constexpr float MIN_WEIGHT = 1.0f / 4096;  // Positions with less weight are skipped in the attention over `QuantizedRows`

/*
 * Operations for `tile`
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
    int    targetDim;

    __device__ __forceinline__ void finish(NoArgs, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        auto const position = [&](int r, int c) { return reinterpret_cast<float2*>(target + size_t(t.row0 + r) * targetDim + c); };
        // Not in one loop with the stores, since each load would have to wait for the previous one
        FOR_ROWS {
            FOR_COLS {
                float2 const y = __ldcg(position(r, c));
                acc[m][n][half16 * 2] += y.x;
                acc[m][n][half16 * 2 + 1] += y.y;
            }
        }
        FOR_ROWS {
            FOR_COLS {
                *position(r, c) = make_float2(acc[m][n][half16 * 2], acc[m][n][half16 * 2 + 1]);
            }
        }
    }
};

// The rows of both matrices alternate, so that each thread has the gate and the value of its units
struct GatedUnits : HalfRows {
    half* target;
    int   nUnits;

    __device__ __forceinline__ void finish(NoArgs, char*, RowId const*, Accumulator& acc, Tile const& t) const {
        FOR_ROWS {
            FOR_COLS {
                float const gate                            = acc[m][n][half16 * 2];
                target[size_t(t.row0 + r) * nUnits + c / 2] = __float2half(gate / (1.0f + __expf(-gate)) * acc[m][n][half16 * 2 + 1]);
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

// Compute the tiles of this block
template<int INNER, class Op>
__device__ __noinline__ void product(char* shared, Op op, half const* weights, int nRows, int nCols, Plan plan) {
    for (int i = blockIdx.x; i < plan.rowTiles * plan.colTiles; i += nBlocks()) {
        tile<INNER>(NoArgs(), shared, op, weights, nRows, nCols / 8, plan, i);
    }
}

/*
 * Rows of HEAD_DIM values with 8 bits and one scale. Each warp has one row, and each lane 4 values of it.
 */
__device__ __forceinline__ void storeQuantized(signed char* rows, float* scales, size_t row, float4 v) {
    int const   lane                                      = threadIdx.x & 31;
    float const largest                                   = warpMax(max(max(fabsf(v.x), fabsf(v.y)), max(fabsf(v.z), fabsf(v.w))));
    float const scale                                     = max(largest, 1e-9f) / 127;
    auto const  round                                     = [&](float y) { return static_cast<signed char>(__float2int_rn(y / scale)); };
    reinterpret_cast<char4*>(rows + row * HEAD_DIM)[lane] = make_char4(round(v.x), round(v.y), round(v.z), round(v.w));
    if (lane == 0) {
        scales[row] = scale;
    }
}

// Normalize a row and multiply it with the 4 weights of this lane
__device__ __forceinline__ float4 normalizeHead(float4 v, float const* weights, float epsilon) {
    float const sum    = warpSum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    float const factor = rsqrtf(sum / HEAD_DIM + epsilon);
    return make_float4(v.x * factor * weights[0], v.y * factor * weights[1], v.z * factor * weights[2], v.w * factor * weights[3]);
}

/*
 * Attention of single queries: each warp computes one head of the keys for one row, and all heads of the query that use it.
 * Its lanes are 4 groups, each of which reads a different position, and 8 parts of 16 values.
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

// 8 bits, see `storeQuantized`
struct QuantizedRows {
    static constexpr bool SKIP = true;

    struct Raw {
        uint4 values;
        float scale;
    };

    signed char const *keys, *values;
    float const *      keyScales, *valueScales;
    int                stride;  // Between two positions, in rows

    __device__ static __forceinline__ Raw load(signed char const* rows, float const* scales, size_t row, int part) {
        return {__ldcg(reinterpret_cast<uint4 const*>(rows + row * HEAD_DIM) + part), __ldcg(scales + row)};
    }
    __device__ __forceinline__ Raw loadKey(int t, int part) const {
        return load(keys, keyScales, size_t(t) * stride, part);
    }
    __device__ __forceinline__ Raw loadValue(int t, int part) const {
        return load(values, valueScales, size_t(t) * stride, part);
    }
    __device__ static __forceinline__ void expand(float (&dst)[PART], Raw const& raw) {
        // The conversion instruction for integers is very slow. Instead, a byte with an offset of 128 becomes the lowest part of
        // 2^23, whose float representation is 0x4b000000.
        unsigned const words[4] = {raw.values.x ^ 0x80808080u, raw.values.y ^ 0x80808080u, raw.values.z ^ 0x80808080u, raw.values.w ^ 0x80808080u};
#pragma unroll
        for (int i = 0; i < PART; ++i) {
            dst[i] = __uint_as_float(__byte_perm(words[i / 4], 0x4b000000u, 0x7550u + i % 4)) - 8388736.0f;
        }
    }
    __device__ static __forceinline__ float scale(Raw const& raw) {
        return raw.scale;
    }
};

// Half precision
struct HalfPrecisionRows {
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

// Attention of `QUERIES` heads over `n` positions. `weights` (QUERIES * n values) and `positions` (n values) are shared memory of
// this warp. The results are written to `target` one after the other.
template<int QUERIES, class Rows>
__device__ __forceinline__ void attend(Rows const& rows, float const (&query)[QUERIES][PART], int n, float* weights, unsigned short* positions, half* target) {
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
            int const t = t0 + i * 4 + group;
            if (t < n) {
                Rows::expand(values, raw[i]);
            }
#pragma unroll
            for (int q = 0; q < QUERIES; ++q) {
                float sum = 0.0f;
                if (t < n) {
#pragma unroll
                    for (int k = 0; k < PART; ++k) {
                        sum += query[q][k] * values[k];
                    }
                }
                sum += __shfl_xor_sync(~0u, sum, 1);
                sum += __shfl_xor_sync(~0u, sum, 2);
                sum += __shfl_xor_sync(~0u, sum, 4);
                if (part == 0 and t < n) {
                    weights[q * n + t] = sum * Rows::scale(raw[i]);
                }
            }
        }
    }
    __syncwarp();
    float total[QUERIES];
#pragma unroll
    for (int q = 0; q < QUERIES; ++q) {
        float* const w    = weights + q * n;
        float        best = -INFINITY;
        for (int t = l; t < n; t += 32) {
            best = max(best, w[t]);
        }
        best     = warpMax(best);
        total[q] = 0.0f;
        for (int t = l; t < n; t += 32) {
            w[t] = __expf(w[t] - best);
            total[q] += w[t];
        }
        total[q] = warpSum(total[q]);
    }

    int nUsed = n;
    if (Rows::SKIP) {
        // Move the positions that any of the queries uses to the front. A thread only overwrites weights that have already
        // been read.
        float minimum[QUERIES];
#pragma unroll
        for (int q = 0; q < QUERIES; ++q) {
            minimum[q] = total[q] * MIN_WEIGHT;
            total[q]   = 0.0f;
        }
        nUsed = 0;
        for (int t0 = 0; t0 < n; t0 += 32) {
            int const t = t0 + l;
            float     w[QUERIES];
            bool      use = false;
#pragma unroll
            for (int q = 0; q < QUERIES; ++q) {
                w[q] = t < n ? weights[q * n + t] : 0.0f;
                use  = use or w[q] >= minimum[q];
            }
            unsigned const used = __ballot_sync(~0u, use and t < n);
            if (used >> l & 1) {
                int const i = nUsed + __popc(used & ((1u << l) - 1));
#pragma unroll
                for (int q = 0; q < QUERIES; ++q) {
                    weights[q * n + i] = w[q];
                    total[q] += w[q];
                }
                positions[i] = t;
            }
            nUsed += __popc(used);
            __syncwarp();
        }
#pragma unroll
        for (int q = 0; q < QUERIES; ++q) {
            total[q] = warpSum(total[q]);
        }
    }

    float sums[QUERIES][PART] = {};
    for (int t0 = 0; t0 < nUsed; t0 += LOADS * 4) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const t = t0 + i * 4 + group; t < nUsed) {
                raw[i] = rows.loadValue(Rows::SKIP ? positions[t] : t, part);
            }
        }
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const t = t0 + i * 4 + group; t < nUsed) {
                Rows::expand(values, raw[i]);
#pragma unroll
                for (int q = 0; q < QUERIES; ++q) {
                    float const w = weights[q * n + t] * Rows::scale(raw[i]);
#pragma unroll
                    for (int k = 0; k < PART; ++k) {
                        sums[q][k] += w * values[k];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < QUERIES; ++q) {
        half result[PART];
#pragma unroll
        for (int k = 0; k < PART; ++k) {
            sums[q][k] += __shfl_xor_sync(~0u, sums[q][k], 8);
            sums[q][k] += __shfl_xor_sync(~0u, sums[q][k], 16);
            result[k] = __float2half(sums[q][k] / total[q]);
        }
        if (group == 0) {
            uint4* const p = reinterpret_cast<uint4*>(target + q * HEAD_DIM + part * PART);
            p[0]           = reinterpret_cast<uint4 const*>(result)[0];
            p[1]           = reinterpret_cast<uint4 const*>(result)[1];
        }
    }
}

/*
 * Normalized input in half precision for the next product, from the state `x`. Each row has DIM values.
 */
template<int DIM>
__device__ __noinline__ void normalize(float const* x, half* input, char* shared, float const* weights, float epsilon, int nRows) {
    static_assert(DIM == THREADS * 4);
    constexpr int LOADS        = 4;  // Rows at once, because of the latency of the memory
    float (*const sums)[WARPS] = reinterpret_cast<float (*)[WARPS]>(shared);
    int const    tid           = threadIdx.x;
    float4 const w             = reinterpret_cast<float4 const*>(weights)[tid];
    for (int row0 = blockIdx.x; row0 < nRows; row0 += LOADS * nBlocks()) {
        float4 v[LOADS];
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const row = row0 + i * nBlocks(); row < nRows) {
                v[i] = __ldcg(reinterpret_cast<float4 const*>(x + size_t(row) * DIM) + tid);
            }
        }
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (row0 + i * nBlocks() < nRows) {
                float const sum = warpSum(v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w);
                if ((tid & 31) == 0) {
                    sums[i][tid >> 5] = sum;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            if (int const row = row0 + i * nBlocks(); row < nRows) {
                float total = 0.0f;
#pragma unroll
                for (int k = 0; k < WARPS; ++k) {
                    total += sums[i][k];
                }
                float const factor                                       = rsqrtf(total / DIM + epsilon);
                half2 const result[2]                                    = {__floats2half2_rn(v[i].x * factor * w.x, v[i].y * factor * w.y), __floats2half2_rn(v[i].z * factor * w.z, v[i].w * factor * w.w)};
                reinterpret_cast<uint2*>(input + size_t(row) * DIM)[tid] = *reinterpret_cast<uint2 const*>(result);
            }
        }
        __syncthreads();
    }
}

// Set 4 values of a state to those of an embedding in half precision
__device__ __forceinline__ void loadEmbedding(float4* x, half const* embedding) {
    uint2 const  raw = reinterpret_cast<uint2 const*>(embedding)[threadIdx.x];
    float2 const a = __half22float2(*reinterpret_cast<half2 const*>(&raw.x)), b = __half22float2(*reinterpret_cast<half2 const*>(&raw.y));
    x[threadIdx.x] = make_float4(a.x, a.y, b.x, b.y);
}

// Rows of both matrices in turns, for `GatedUnits`
inline std::vector<float> interleaveRows(std::vector<float> const& a, std::vector<float> const& b, size_t cols) {
    std::vector<float> both;
    both.reserve(a.size() + b.size());
    for (size_t row = 0; row < a.size(); row += cols) {
        both.insert(both.end(), a.begin() + row, a.begin() + row + cols);
        both.insert(both.end(), b.begin() + row, b.begin() + row + cols);
    }
    return both;
}

}  // namespace CudaKernel
}  // namespace Search

#endif  // CUDA_SEARCH_TRANSFORMER_BLOCKS_CUH
