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
#ifndef CUDA_SEARCH_HH
#define CUDA_SEARCH_HH

#include <map>
#include <memory>

#include <Search/SearchV3.hh>

#include "CudaSearchKernel.hh"

namespace Search {

/*
 * Search that runs entirely on the GPU. This class only collects the encoder states of the segments, passes them to a
 * `CudaSearchKernel` as a batch, and creates the tracebacks from the labels that it returns.
 *
 * Each `decodeStep` decodes all segments whose features are complete from start to end. There are no results before that,
 * and only the single best one afterwards. The labels of the kernel are the lemma ids of the lexicon. All words of the
 * traceback have the acoustic score of the whole segment, since kernels don't return the scores of the steps.
 */
class CudaSearch : public SearchAlgorithmV3 {
public:
    CudaSearch(Core::Configuration const& config, std::unique_ptr<CudaSearchKernel> kernel);

    Speech::ModelCombination::Mode requiredModelCombination() const override;
    bool                           setModelCombination(Speech::ModelCombination const& modelCombination) override;

    size_t                        maxActiveSegments() const override;
    size_t                        numActiveSegments() const override;
    Core::Expected<SegmentHandle> addSegment(std::string const& name = "") override;
    Core::Status                  signalNoMoreFeatures(SegmentHandle segment) override;
    Core::Status                  putFeature(SegmentHandle segment, Nn::DataView const& feature) override;
    Core::Status                  putFeatures(SegmentHandle segment, Nn::DataView const& features, size_t nTimesteps) override;
    bool                          isFinished(SegmentHandle segment) const override;
    void                          removeSegment(SegmentHandle segment) override;
    std::vector<SegmentHandle>    segments() const override;

    Core::Ref<const Traceback>      getCurrentBestTraceback(SegmentHandle segment) const override;
    Core::Ref<const LatticeAdaptor> getCurrentBestWordLattice(SegmentHandle segment) const override;
    Core::Ref<const LatticeTrace>   getCurrentBestLatticeTrace(SegmentHandle segment) const override;
    Core::Ref<const LatticeTrace>   getCommonPrefix(SegmentHandle segment) const override;

    Core::Expected<bool> decodeStep() override;

private:
    struct Segment {
        std::vector<CudaSearchKernel::Chunk> chunks;
        size_t                               nFrames          = 0ul;
        bool                                 featuresComplete = false;
        bool                                 finished         = false;
        CudaSearchKernel::Result             result           = {};
    };

    std::unique_ptr<CudaSearchKernel>             kernel_;
    Core::Ref<const Bliss::Lexicon>               lexicon_;
    std::vector<Bliss::LemmaPronunciation const*> pronunciations_;  // Indexed by label
    std::map<SegmentHandle, Segment>              segments_;
    SegmentHandle                                 nextHandle_;

    Core::Expected<Segment*> unfinishedSegment(SegmentHandle segment);
};

}  // namespace Search

#endif  // CUDA_SEARCH_HH
