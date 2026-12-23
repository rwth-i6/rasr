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
#include "CudaSearch.hh"

#include <algorithm>

namespace Search {

CudaSearch::CudaSearch(Core::Configuration const& config, std::unique_ptr<CudaSearchKernel> kernel)
        : Core::Component(config),
          SearchAlgorithmV3(config),
          kernel_(std::move(kernel)),
          lexicon_(),
          pronunciations_(),
          segments_(),
          nextHandle_(0ul) {}

Speech::ModelCombination::Mode CudaSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLexicon;
}

bool CudaSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_ = modelCombination.lexicon();
    pronunciations_.assign(kernel_->nLabels(), nullptr);
    auto lemmas = lexicon_->lemmas();
    for (auto it = lemmas.first; it != lemmas.second; ++it) {
        auto const prons = (*it)->pronunciations();
        if (size_t((*it)->id()) < pronunciations_.size() and prons.first != prons.second) {
            pronunciations_[(*it)->id()] = prons.first;
        }
    }
    auto const missing = std::find(pronunciations_.begin(), pronunciations_.end(), nullptr);
    if (missing != pronunciations_.end()) {
        warning() << "The lexicon has no lemma with a pronunciation for label " << missing - pronunciations_.begin() << " of the search kernel, which has " << pronunciations_.size() << " labels";
        return false;
    }
    return true;
}

size_t CudaSearch::maxActiveSegments() const {
    return kernel_->maxSegments();
}

size_t CudaSearch::numActiveSegments() const {
    return std::count_if(segments_.begin(), segments_.end(), [](auto const& entry) { return not entry.second.finished; });
}

Core::Expected<CudaSearch::SegmentHandle> CudaSearch::addSegment(std::string const& name) {
    if (numActiveSegments() >= maxActiveSegments()) {
        return std::unexpected(Core::Status(Core::StatusCode::FailedPrecondition, "Too many unfinished segments"));
    }
    segments_.emplace(nextHandle_, Segment());
    return nextHandle_++;
}

Core::Expected<CudaSearch::Segment*> CudaSearch::unfinishedSegment(SegmentHandle segment) {
    auto it = segments_.find(segment);
    if (it == segments_.end() or it->second.featuresComplete) {
        return std::unexpected(Core::Status(Core::StatusCode::FailedPrecondition, "Segment " + std::to_string(segment) + " doesn't exist or doesn't accept features any more"));
    }
    return &it->second;
}

Core::Status CudaSearch::signalNoMoreFeatures(SegmentHandle segment) {
    TRY(unfinishedSegment(segment))->featuresComplete = true;
    return Core::Status();
}

Core::Status CudaSearch::putFeature(SegmentHandle segment, Nn::DataView const& feature) {
    return putFeatures(segment, feature, 1ul);
}

Core::Status CudaSearch::putFeatures(SegmentHandle segment, Nn::DataView const& features, size_t nTimesteps) {
    Segment* s = TRY(unfinishedSegment(segment));
    if (features.size() != nTimesteps * kernel_->featureDim()) {
        return Core::Status(Core::StatusCode::InvalidArgument, "The search needs features of size " + std::to_string(kernel_->featureDim()));
    }
    if (s->nFrames + nTimesteps > kernel_->maxSegmentFrames()) {
        return Core::Status(Core::StatusCode::InvalidArgument, "Segment is longer than the " + std::to_string(kernel_->maxSegmentFrames()) + " frames that the kernel supports");
    }
    if (nTimesteps > 0ul) {
        s->chunks.push_back({features, nTimesteps});
        s->nFrames += nTimesteps;
    }
    return Core::Status();
}

bool CudaSearch::isFinished(SegmentHandle segment) const {
    return segments_.at(segment).finished;
}

void CudaSearch::removeSegment(SegmentHandle segment) {
    segments_.erase(segment);
}

std::vector<CudaSearch::SegmentHandle> CudaSearch::segments() const {
    std::vector<SegmentHandle> handles;
    for (auto const& [handle, segment] : segments_) {
        handles.push_back(handle);
    }
    return handles;
}

Core::Ref<const Traceback> CudaSearch::getCurrentBestTraceback(SegmentHandle segment) const {
    auto const& result    = segments_.at(segment).result;
    auto        traceback = Core::ref(new Traceback());
    for (auto const& label : result.labels) {
        traceback->push_back(TracebackItem(pronunciations_.at(label.id), label.frame + 1, {-result.score, 0.0f}, {}));
    }
    return traceback;
}

Core::Ref<const LatticeAdaptor> CudaSearch::getCurrentBestWordLattice(SegmentHandle segment) const {
    warning() << "The search doesn't support lattices";
    return {};
}

Core::Ref<const LatticeTrace> CudaSearch::getCurrentBestLatticeTrace(SegmentHandle segment) const {
    warning() << "The search doesn't support lattices";
    return {};
}

Core::Ref<const LatticeTrace> CudaSearch::getCommonPrefix(SegmentHandle segment) const {
    return {};
}

Core::Expected<bool> CudaSearch::decodeStep() {
    std::vector<Segment*>                             batch;
    std::vector<std::vector<CudaSearchKernel::Chunk>> chunks;
    for (auto& [handle, segment] : segments_) {
        if (segment.featuresComplete and not segment.finished) {
            batch.push_back(&segment);
            chunks.push_back(segment.chunks);
        }
    }
    if (batch.empty()) {
        return false;
    }
    auto results = TRY(kernel_->decode(chunks));
    verify(results.size() == batch.size());
    for (size_t i = 0ul; i < batch.size(); ++i) {
        batch[i]->result   = std::move(results[i]);
        batch[i]->finished = true;
        batch[i]->chunks.clear();
    }
    return true;
}

}  // namespace Search
