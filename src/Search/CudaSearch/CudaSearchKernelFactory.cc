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
#include "CudaSearchKernelFactory.hh"

#include <Core/Parameter.hh>

#ifdef MODULE_CUDA
#include "Kernels/CohereTranscribe2GreedyEnOfflineV1/Kernel.hh"
#include "Kernels/Granite5TurboCtcGreedyOfflineV1/Kernel.hh"
#include "Kernels/ParakeetTdtV2GreedyOfflineV1/Kernel.hh"
#include "Kernels/Qwen3Asr06BGreedyEnOfflineV1/Kernel.hh"
#endif
#ifdef MODULE_TORCH
#include <Torch/GraphedBeamSearch.hh>
#endif

namespace Search {

static const Core::ParameterString paramKernel(
        "kernel", "name and version of a handwritten kernel, or exported-graph", "");

static const Core::ParameterString paramModelFile(
        "model-file", "weights for a handwritten kernel (safetensors), or directory of an exported graph", "");

static const Core::ParameterInt paramMaxSegments(
        "max-segments", "maximum number of segments per batch of a handwritten kernel", 1024, 1);

static const Core::ParameterInt paramMaxSegmentFrames(
        "max-segment-frames", "maximum number of encoder frames per segment of a handwritten kernel", 500, 1);

static const Core::ParameterBool paramUseGraph(
        "use-graph", "run all steps of an exported graph in one CUDA graph; without it, the CPU launches each step, e.g. for profiling", true);

Core::Expected<std::unique_ptr<CudaSearchKernel>> createCudaSearchKernel(Core::Configuration const& config) {
    std::string const name = paramKernel(config);
#ifdef MODULE_CUDA
    if (name == "cohere-transcribe-2.0_greedy-en_offline_v1") {
        return CohereTranscribe2GreedyEnOfflineV1::create(paramModelFile(config), paramMaxSegments(config), paramMaxSegmentFrames(config));
    }
    if (name == "granite-5.0-turboctc_greedy_offline_v1") {
        return Granite5TurboCtcGreedyOfflineV1::create(paramModelFile(config), paramMaxSegments(config), paramMaxSegmentFrames(config));
    }
    if (name == "parakeet-tdt-v2_greedy_offline_v1") {
        return ParakeetTdtV2GreedyOfflineV1::create(paramModelFile(config), paramMaxSegments(config), paramMaxSegmentFrames(config));
    }
    if (name == "qwen3-asr-0.6b_greedy-en_offline_v1") {
        return Qwen3Asr06BGreedyEnOfflineV1::create(paramModelFile(config), paramMaxSegments(config), paramMaxSegmentFrames(config));
    }
#endif
#ifdef MODULE_TORCH
    if (name == "exported-graph") {
        return Torch::GraphedBeamSearch::create(paramModelFile(config), paramUseGraph(config));
    }
#endif
    return std::unexpected(Core::Status(Core::StatusCode::NotFound, "Unknown search kernel \"" + name + "\". Handwritten kernels need MODULE_CUDA, exported graphs MODULE_TORCH."));
}

}  // namespace Search
