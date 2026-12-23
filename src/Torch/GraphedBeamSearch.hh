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
#ifndef TORCH_GRAPHED_BEAM_SEARCH_HH
#define TORCH_GRAPHED_BEAM_SEARCH_HH

#include <memory>
#include <string>
#include <vector>

#include <Search/CudaSearch/CudaSearchKernel.hh>

namespace Torch {

/*
 * Batched beam search whose step (model and search logic) is a PyTorch module compiled with AOTInductor.
 * All steps of a batch run on the GPU in one CUDA graph with a while loop.
 *
 * The package directory contains `config.pt` and
 *   init.pt2: encoder states [B, T, F]             -> projected encoder states, state...
 *   step.pt2: projected states, lengths, state...  -> state..., labels [B, K], back pointers [B, K], any hypothesis active
 * The last label is blank and ends a frame. The state contains the scores at index 1 and the number of labels at index 4. Negative labels pad finished hypotheses.
 */
class GraphedBeamSearch : public Search::CudaSearchKernel {
public:
    // `useGraph`: if false, the CPU launches each step, which is only useful for profiling
    static Core::Expected<std::unique_ptr<GraphedBeamSearch>> create(std::string const& packageDir, bool useGraph);
    ~GraphedBeamSearch();

    size_t maxSegments() const override;
    size_t maxSegmentFrames() const override;
    size_t featureDim() const override;
    size_t nLabels() const override;

    Core::Expected<std::vector<Result>> decode(std::vector<std::vector<Chunk>> const& segments) override;

private:
    class Impl;  // Hides PyTorch, whose macros and those of RASR are in conflict

    std::unique_ptr<Impl> impl_;

    GraphedBeamSearch(std::unique_ptr<Impl> impl);
};

}  // namespace Torch

#endif  // TORCH_GRAPHED_BEAM_SEARCH_HH
