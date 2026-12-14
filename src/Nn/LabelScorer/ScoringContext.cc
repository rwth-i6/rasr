/** Copyright 2024 RWTH Aachen University. All rights reserved.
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
#include "ScoringContext.hh"

#include <algorithm>

#include <Core/Assertions.hh>
#include <Core/Hash.hh>
#include <Core/MurmurHash.hh>

namespace Nn {

typedef Mm::EmissionIndex LabelIndex;

size_t labelSeqHash(std::vector<LabelIndex> const& labelSeq) {
    return Core::MurmurHash3_x64_64(reinterpret_cast<void const*>(labelSeq.data()), labelSeq.size() * sizeof(LabelIndex), 0x78b174eb);
}

bool labelSeqEqual(std::vector<LabelIndex> const& lhs, std::vector<LabelIndex> const& rhs) {
    return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
}

/*
 * =============================
 * ==== BoundedLabelHistory ====
 * =============================
 */

namespace {

// Start value and seed of the chained prefix hash
constexpr u32 prefixHashSeed = 0x78b174eb;

}  // namespace

BoundedLabelHistory::BoundedLabelHistory()
        : length(0ul), prefixHash(prefixHashSeed), recentLabels() {}

BoundedLabelHistory::BoundedLabelHistory(BoundedLabelHistory const& predecessor, LabelIndex nextLabel, size_t maxRecentLabels)
        : length(predecessor.length + 1ul), prefixHash(predecessor.prefixHash), recentLabels() {
    verify(maxRecentLabels > 0ul);
    auto keepFrom = predecessor.recentLabels.begin();
    if (predecessor.recentLabels.size() >= maxRecentLabels) {
        // Fold the labels that drop out of the window into the prefix hash, oldest first
        auto dropEnd = predecessor.recentLabels.end() - (maxRecentLabels - 1ul);
        for (; keepFrom != dropEnd; ++keepFrom) {
            u64 const chain[2] = {prefixHash, static_cast<u64>(*keepFrom)};
            prefixHash         = Core::MurmurHash3_x64_64(reinterpret_cast<void const*>(chain), sizeof(chain), prefixHashSeed);
        }
    }
    // Reserve only what is kept, so a large `maxRecentLabels` doesn't allocate that much for every history
    recentLabels.reserve(std::min(maxRecentLabels, predecessor.recentLabels.size() + 1ul));
    recentLabels.insert(recentLabels.end(), keepFrom, predecessor.recentLabels.end());
    recentLabels.push_back(nextLabel);
}

bool BoundedLabelHistory::empty() const {
    return length == 0ul;
}

LabelIndex BoundedLabelHistory::back() const {
    verify(not recentLabels.empty());
    return recentLabels.back();
}

size_t BoundedLabelHistory::hash() const {
    return Core::combineHashes(prefixHash, labelSeqHash(recentLabels));
}

bool BoundedLabelHistory::operator==(BoundedLabelHistory const& other) const {
    return length == other.length and prefixHash == other.prefixHash and labelSeqEqual(recentLabels, other.recentLabels);
}

/*
 * =============================
 * ====== ScoringContext =======
 * =============================
 */
size_t ScoringContext::hash() const {
    return 0ul;
}

bool ScoringContext::isEqual(ScoringContextRef const& other) const {
    return true;
}

/*
 * =============================
 * ==== StepScoringContext =====
 * =============================
 */
size_t StepScoringContext::hash() const {
    return currentStep;
}

bool StepScoringContext::isEqual(ScoringContextRef const& other) const {
    StepScoringContext const* o = dynamic_cast<StepScoringContext const*>(other.get());
    return o != nullptr and currentStep == o->currentStep;
}

/*
 * ================================
 * ==== SeqStepScoringContext =====
 * ================================
 */
size_t SeqStepScoringContext::hash() const {
    return Core::combineHashes(currentStep, labelSeqHash(labelSeq));
}

bool SeqStepScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<SeqStepScoringContext const*>(other.get());
    if (otherPtr == nullptr) {
        return false;
    }
    if (currentStep != otherPtr->currentStep) {
        return false;
    }
    if (labelSeq.size() != otherPtr->labelSeq.size()) {
        return false;
    }
    return labelSeqEqual(labelSeq, otherPtr->labelSeq);
}

}  // namespace Nn
