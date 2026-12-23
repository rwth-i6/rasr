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
#ifndef TORCH_WHILE_NODE_HH
#define TORCH_WHILE_NODE_HH

#include <functional>

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "LoopCondition.hh"

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t const status_ = (call);                                                  \
        TORCH_CHECK(status_ == cudaSuccess, #call " failed: ", cudaGetErrorString(status_)); \
    } while (false)

/*
 * Memory pool for the tensors that are allocated while a loop body is captured. The addresses are baked into the graph,
 * so the pool must live as long as the graph and must not be shared with anything that runs outside of it.
 */
class BodyMemoryPool {
public:
    explicit BodyMemoryPool(c10::DeviceIndex device)
            : device_(device), id_(at::cuda::graph_pool_handle()) {
        c10::cuda::CUDACachingAllocator::createOrIncrefPool(device_, id_);
    }
    ~BodyMemoryPool() {
        c10::cuda::CUDACachingAllocator::releasePool(device_, id_);
    }
    BodyMemoryPool(BodyMemoryPool const&)            = delete;
    BodyMemoryPool& operator=(BodyMemoryPool const&) = delete;

    // Serve all allocations made for `stream` during `f` from this pool
    void allocateDuring(cudaStream_t stream, std::function<void()> const& f) {
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(device_, id_, [stream](cudaStream_t s) { return s == stream; });
        try {
            f();
        }
        catch (...) {
            c10::cuda::CUDACachingAllocator::endAllocateToPool(device_, id_);
            throw;
        }
        c10::cuda::CUDACachingAllocator::endAllocateToPool(device_, id_);
    }

private:
    c10::DeviceIndex       device_;
    c10::cuda::MempoolId_t id_;
};

/*
 * Add a node `while (*condition) body()` to the graph that is being captured on the current stream.
 * `condition` is a bool scalar in device memory which `body` has to update in place.
 */
inline void captureWhile(at::Tensor const& condition, BodyMemoryPool& pool, std::function<void(c10::cuda::CUDAStream)> const& body) {
    TORCH_CHECK(condition.is_cuda() and condition.numel() == 1 and condition.scalar_type() == at::kBool);
    auto const* conditionPtr = static_cast<bool const*>(condition.data_ptr());

    cudaStream_t               stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaStreamCaptureStatus    status;
    cudaGraph_t                graph           = nullptr;
    cudaGraphNode_t*           dependencies    = nullptr;
    size_t                     numDependencies = 0;
    cudaGraphConditionalHandle handle;

    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr));
    TORCH_CHECK(status == cudaStreamCaptureStatusActive, "captureWhile needs an active capture on the current stream");
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph));
    CUDA_CHECK(launchSetCondition(stream, handle, conditionPtr));

    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, const_cast<cudaGraphNode_t const**>(&dependencies), &numDependencies));
    cudaGraphNodeParams params = {};
    params.type                = cudaGraphNodeTypeConditional;
    params.conditional.handle  = handle;
    params.conditional.type    = cudaGraphCondTypeWhile;
    params.conditional.size    = 1;
    cudaGraphNode_t node;
    CUDA_CHECK(cudaGraphAddNode(&node, graph, dependencies, numDependencies, &params));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies));

    // The body has to be captured on a stream of its own
    c10::cuda::CUDAStream bodyStream = c10::cuda::getStreamFromPool();
    TORCH_CHECK(bodyStream.stream() != stream);
    c10::cuda::CUDAStreamGuard guard(bodyStream);
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(bodyStream.stream(), params.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    pool.allocateDuring(bodyStream.stream(), [&]() { body(bodyStream); });
    CUDA_CHECK(launchSetCondition(bodyStream.stream(), handle, conditionPtr));
    CUDA_CHECK(cudaStreamEndCapture(bodyStream.stream(), nullptr));
}

#endif  // TORCH_WHILE_NODE_HH
