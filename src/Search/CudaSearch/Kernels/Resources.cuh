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
#ifndef CUDA_SEARCH_RESOURCES_CUH
#define CUDA_SEARCH_RESOURCES_CUH

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "BuildingBlocks.cuh"

namespace Search {
namespace CudaKernel {

inline void check(cudaError_t error, char const* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

/*
 * Memory and stream of a kernel that uses the building blocks, on CUDA device 0. Failures are thrown as `std::exception`.
 */
class Resources {
public:
    cudaStream_t stream = nullptr;

    explicit Resources(void const* kernel)
            : kernel_(kernel) {
        int device = 0;
        check(cudaGetDevice(&device), "device");
        if (device != 0) {
            throw std::runtime_error("CUDA device 0 must be the current device");
        }
        check(cudaDeviceGetAttribute(&blocks_, cudaDevAttrMultiProcessorCount, device), "device attribute");
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES), "shared memory");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }

    ~Resources() {
        for (void* p : deviceMemory_) {
            cudaFree(p);
        }
        for (void* p : hostMemory_) {
            cudaFreeHost(p);
        }
        cudaStreamDestroy(stream);
    }

    Resources(Resources const&)            = delete;
    Resources& operator=(Resources const&) = delete;

    // Number of blocks of the kernel
    int blocks() const {
        return blocks_;
    }

    // The memory exists as long as this object
    template<class T>
    T* device(size_t n) {
        void* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)), "allocation");
        deviceMemory_.push_back(p);
        return static_cast<T*>(p);
    }

    template<class T>
    T* host(size_t n) {
        void* p = nullptr;
        check(cudaMallocHost(&p, n * sizeof(T)), "host allocation");
        hostMemory_.push_back(p);
        return static_cast<T*>(p);
    }

    template<class T>
    T const* upload(std::vector<T> const& v) {
        T* p = device<T>(v.size());
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy of the weights");
        return p;
    }

    // Concatenation of matrices, given with their number of rows, for `tile`. Filled up to a multiple of 8 rows.
    // `source(row, nRows)` is the original position of a row of a matrix with `nRows` rows.
    template<class F>
    half const* uploadMatrix(std::vector<std::pair<float const*, int>> const& matrices, int cols, F const& source) {
        size_t nRows = 0;
        for (auto const& [matrix, rows] : matrices) {
            nRows += rows;
        }
        std::vector<half> v((nRows + 7) / 8 * 8 * cols, __float2half(0.0f));
        half*             target = v.data();
        for (auto const& [matrix, rows] : matrices) {
            for (int i = 0; i < rows; ++i) {
                float const* row = matrix + size_t(source(i, rows)) * cols;
                for (int k = 0; k < cols; ++k) {
                    *target++ = __float2half(row[k]);
                }
            }
        }
        return upload(v);
    }

    half const* uploadMatrix(std::vector<std::pair<float const*, int>> const& matrices, int cols) {
        return uploadMatrix(matrices, cols, [](int row, int) { return row; });
    }

    // Best split of a product with up to `maxRows` rows, for each number of blocks of 16 rows
    Plan const* uploadPlans(int maxRows, int colBlocks, int inner) {
        std::vector<Plan> plans(1);
        for (int rowBlocks = 1; rowBlocks <= (maxRows + 15) / 16; ++rowBlocks) {
            plans.push_back(makePlan(rowBlocks, colBlocks, inner, blocks_));
        }
        return upload(plans);
    }

    // Start the kernel with its only parameter `args`
    void launch(void* args) {
        void* kernelArgs[] = {args};
        // Cooperative: guarantees that all blocks are resident at the same time
        check(cudaLaunchCooperativeKernel(kernel_, dim3(blocks_), dim3(THREADS), kernelArgs, SHARED_BYTES, stream), "launch");
    }

private:
    void const*        kernel_;
    int                blocks_ = 0;
    std::vector<void*> deviceMemory_, hostMemory_;
};

}  // namespace CudaKernel
}  // namespace Search

#endif  // CUDA_SEARCH_RESOURCES_CUH
