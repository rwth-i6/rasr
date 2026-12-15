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

#include "CtcPrefixLabelScorer.hh"

#include <Core/XmlStream.hh>

#include <Nn/Module.hh>
#include <cmath>
#include <limits>
#include "ScoringContext.hh"

namespace {

using namespace Nn;

// Compute score difference while accounting for inf values
Score scoreDelta(Score extScore, Score prefixScore) {
    if (std::isinf(extScore) or std::isinf(prefixScore)) {
        return Core::Type<Score>::max;
    }
    return extScore - prefixScore;
}

// Compute score of extended prefix consisting of a base prefix from `scoringContext_` plus `labelIndex` afterwards.
// This is decomposed into the sum of scores of the extended prefix occurring with `labelIndex` first observed
// at time t, which can be computed as the score of the base prefix occurring up to time t-1 plus an emission
// of `labelIndex` at time t.
Score extendedPrefixScore(
        CtcPrefixScoringContextRef const&               scoringContext,
        LabelIndex                                      labelIndex,
        std::shared_ptr<Math::FastMatrix<Score>> const& ctcScores) {
    verify(scoringContext->timePrefixScores);

    // Degenerate case such as empty segment
    if (ctcScores->nColumns() == 0 or scoringContext->timePrefixScores->empty()) {
        return std::numeric_limits<Score>::infinity();
    }

    // Check whether result is already cached
    auto it = scoringContext->extScores.find(labelIndex);
    if (it != scoringContext->extScores.end()) {
        return it->second;
    }

    // Compute totalScore by summing over all timesteps
    // t = 0
    Score totalScore;
    if (scoringContext->labelSeq.empty()) {
        totalScore = ctcScores->at(labelIndex, 0);
    }
    else {
        totalScore = std::numeric_limits<Score>::infinity();
    }

    // t > 0
    for (size_t t = 1ul; t < ctcScores->nColumns(); ++t) {
        Score timestepScore;
        if (not scoringContext->labelSeq.empty() and labelIndex == scoringContext->labelSeq.back()) {
            // If prefix ends in the same token as `labelIndex` there must a blank between, thus the prefix can only end in blank at t-1
            timestepScore = scoringContext->timePrefixScores->at(t - 1).blankEndingScore;
        }
        else {
            // If prefix ends in a different token as `labelIndex` it can end in both blank or non-blank at t-1
            timestepScore = scoringContext->timePrefixScores->at(t - 1).totalScore();
        }
        timestepScore += ctcScores->at(labelIndex, t);
        totalScore = Math::scoreSum(totalScore, timestepScore);
    }
    scoringContext->extScores.emplace(labelIndex, totalScore);  // Cache result to avoid repeated computation

    return totalScore;
}

}  // namespace

namespace Nn {

/*
 * ==============================
 * == CtcPrefixScoringContext ===
 * ==============================
 */

Score CtcPrefixScoringContext::PrefixScore::totalScore() const {
    return Math::scoreSum(blankEndingScore, nonBlankEndingScore);
}

CtcPrefixScoringContext::CtcPrefixScoringContext()
        : labelSeq(), parent(), timePrefixScores(), prefixScore(), extScores(), requiresFinalize(true) {}

CtcPrefixScoringContext::CtcPrefixScoringContext(std::vector<LabelIndex>&& seq, ScoringContextRef const& parent)
        : labelSeq(std::move(seq)), parent(parent), timePrefixScores(), prefixScore(), extScores(), requiresFinalize(true) {}

bool CtcPrefixScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<const CtcPrefixScoringContext*>(other.get());
    if (otherPtr == nullptr) {
        return false;
    }

    return labelSeqEqual(labelSeq, otherPtr->labelSeq);
}

size_t CtcPrefixScoringContext::hash() const {
    return labelSeqHash(labelSeq);
}

/*
 * =============================
 * == CtcPrefixScoreAccessor ===
 * =============================
 */

CtcPrefixScoreAccessor::CtcPrefixScoreAccessor(CtcPrefixScoringContextRef const& scoringContext, std::shared_ptr<Math::FastMatrix<Score>> const& ctcScores, Core::ConcurrentStopWatch& scoringTime, Core::ConcurrentStopWatch& prefixExtensionTime)
        : scoringContext_(scoringContext),
          ctcScores_(ctcScores),
          scoringTime_(scoringTime),
          prefixExtensionTime_(prefixExtensionTime) {
}

Score CtcPrefixScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    Core::ConcurrentStopWatch::Scope timer(scoringTime_);
    Core::ConcurrentStopWatch::Scope extensionTimer(prefixExtensionTime_);

    // Since this function should return the score-delta for the new label, subtract the total score of the base prefix
    // before returning.
    verify(scoringContext_->prefixScore);
    verify(scoringContext_->timePrefixScores);

    // Degenerate case such as empty segment
    if (ctcScores_->nColumns() == 0 or scoringContext_->timePrefixScores->empty()) {
        return Core::Type<Score>::max;
    }

    if (transitionType == SENTENCE_END) {
        // Score of the exact prefix at the last timestep
        return scoreDelta(scoringContext_->timePrefixScores->back().totalScore(), *scoringContext_->prefixScore);
    }

    // Score of the extended prefix with any arbitrary suffix
    return scoreDelta(extendedPrefixScore(scoringContext_, labelIndex, ctcScores_), *scoringContext_->prefixScore);
}

/*
 * =============================
 * === CtcPrefixLabelScorer ====
 * =============================
 */

const Core::ParameterInt CtcPrefixLabelScorer::paramBlankIndex("blank-label-index", "Index of blank symbol in vocabulary.");
const Core::ParameterInt CtcPrefixLabelScorer::paramVocabSize("vocab-size", "Number of labels in CTC scorer vocabulary.");

CtcPrefixLabelScorer::CtcPrefixLabelScorer(Core::Configuration const& config, ModelCache& modelCache)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::LM),
          blankIndex_(paramBlankIndex(config)),
          vocabSize_(paramVocabSize(config)),
          ctcScorer_(Module::instance().labelScorerFactory().createLabelScorer(select("ctc-scorer"), modelCache)),
          segmentData_() {
}

CtcPrefixLabelScorer::SegmentData::SegmentData(size_t vocabSize)
        : expectMoreFeatures(true),
          ctcScores(std::make_shared<Math::FastMatrix<Score>>(vocabSize, 0)) {}

CtcPrefixLabelScorer::SegmentData& CtcPrefixLabelScorer::segmentData(SegmentId segment) {
    return segmentData_.try_emplace(segment, vocabSize_).first->second;
}

Core::Ref<ScaledLabelScorer> CtcPrefixLabelScorer::getCtcLabelScorer() const {
    return ctcScorer_;
}

void CtcPrefixLabelScorer::logStatistics() const {
    Precursor::logStatistics();
    ctcScorer_->logStatistics();
}

Core::Status CtcPrefixLabelScorer::signalNoMoreFeatures() {
    return signalNoMoreSegmentFeatures(defaultSegmentId);
}

Core::Status CtcPrefixLabelScorer::addInput(DataView const& input) {
    return ctcScorer_->addInput(input);
}

Core::Status CtcPrefixLabelScorer::addInputs(DataView const& inputs, size_t nTimesteps) {
    return ctcScorer_->addInputs(inputs, nTimesteps);
}

Core::Expected<ScoringContextRef> CtcPrefixLabelScorer::getInitialScoringContext() {
    return getInitialSegmentScoringContext(defaultSegmentId);
}

Core::Expected<ScoringContextRef> CtcPrefixLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    auto context = Core::ref(dynamic_cast<CtcPrefixScoringContext const*>(scoringContext.get()));

    std::vector<LabelIndex> newLabelSeq(context->labelSeq);
    newLabelSeq.push_back(nextToken);

    auto newContext     = Core::ref(new CtcPrefixScoringContext(std::move(newLabelSeq), scoringContext));
    newContext->segment = context->segment;
    return newContext;
}

void CtcPrefixLabelScorer::resetInternal() {
    ctcScorer_->reset();
    segmentData_.clear();
}

void CtcPrefixLabelScorer::resetStatisticsInternal() {
    ctcScoreCollectionTime_.reset();
    prefixFinalizationTime_.reset();
    prefixExtensionTime_.reset();
    ctcScorer_->resetStatistics();
}

Core::Expected<std::optional<ScoreAccessorRef>> CtcPrefixLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    auto& data = segmentData(scoringContext->segment);
    if (data.expectMoreFeatures) {
        countUncomputedAccessors();
        return std::nullopt;
    }

    auto context = Core::ref(dynamic_cast<const CtcPrefixScoringContext*>(scoringContext.get()));
    if (not context->requiresFinalize) {
        countUncomputedAccessors();
    }
    finalizeScoringContext(context, data.ctcScores);

    return Core::ref(new CtcPrefixScoreAccessor(context, data.ctcScores, lazyScoringTime_, prefixExtensionTime_));
}

bool CtcPrefixLabelScorer::supportsMultipleSegments() const {
    return ctcScorer_->supportsMultipleSegments();
}

void CtcPrefixLabelScorer::addSegment(SegmentId segment) {
    ctcScorer_->addSegment(segment);
    segmentData_.erase(segment);
    segmentData(segment);
}

void CtcPrefixLabelScorer::removeSegment(SegmentId segment) {
    ctcScorer_->removeSegment(segment);
    segmentData_.erase(segment);
}

Core::Status CtcPrefixLabelScorer::signalNoMoreSegmentFeatures(SegmentId segment) {
    if (segment == defaultSegmentId) {
        TRY(ctcScorer_->signalNoMoreFeatures());
    }
    else {
        TRY(ctcScorer_->signalNoMoreSegmentFeatures(segment));
    }
    segmentData(segment).expectMoreFeatures = false;
    ctcScoreCollectionTime_.start();
    Core::Status status = setupCTCScores(segment);
    ctcScoreCollectionTime_.stop();
    return status;
}

Core::Expected<ScoringContextRef> CtcPrefixLabelScorer::getInitialSegmentScoringContext(SegmentId segment) {
    auto context     = Core::ref(new CtcPrefixScoringContext());
    context->segment = segment;
    return context;
}

Core::Status CtcPrefixLabelScorer::addSegmentInput(SegmentId segment, DataView const& input) {
    return ctcScorer_->addSegmentInput(segment, input);
}

Core::Status CtcPrefixLabelScorer::addSegmentInputs(SegmentId segment, DataView const& inputs, size_t nTimesteps) {
    return ctcScorer_->addSegmentInputs(segment, inputs, nTimesteps);
}

void CtcPrefixLabelScorer::logScoringBreakdown() const {
    statisticsChannel_ << Core::XmlFull("prefix-finalization-time", prefixFinalizationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("prefix-extension-time", prefixExtensionTime_.elapsedMilliseconds());
}

void CtcPrefixLabelScorer::logAdditionalStatistics() const {
    statisticsChannel_ << Core::XmlFull("ctc-score-collection-time", ctcScoreCollectionTime_.elapsedMilliseconds()) + Core::XmlAttribute("unit", "milliseconds");
}

Core::Status CtcPrefixLabelScorer::setupCTCScores(SegmentId segment) {
    ScoringContextRef ctcScorerContext = segment == defaultSegmentId ? TRY(ctcScorer_->getInitialScoringContext()) : TRY(ctcScorer_->getInitialSegmentScoringContext(segment));

    // Collect score accessors for all timesteps
    std::vector<ScoreAccessorRef> scoreAccessors;
    while (true) {
        std::optional<ScoreAccessorRef> scoreAccessor = TRY(ctcScorer_->getScoreAccessor(ctcScorerContext));
        if (not scoreAccessor) {
            break;
        }
        scoreAccessors.push_back(*scoreAccessor);

        // Transition type and next token assumed to not influence the scoring context
        ctcScorerContext = TRY(ctcScorer_->extendedScoringContext(ctcScorerContext, invalidLabelIndex, LABEL_TO_BLANK));
    }

    // Write score values into matrix
    auto& ctcScores = *segmentData(segment).ctcScores;
    ctcScores.resize(vocabSize_, scoreAccessors.size());
    for (size_t t = 0ul; t < scoreAccessors.size(); ++t) {
        for (size_t v = 0ul; v < vocabSize_; ++v) {
            // Transition type can be anything as we assume that the score is independent of it
            ctcScores.at(v, t) = scoreAccessors[t]->getScore(Nn::TransitionType::LABEL_TO_BLANK, v);
        }
    }
    return Core::Status();
}

void CtcPrefixLabelScorer::finalizeScoringContext(CtcPrefixScoringContextRef const& scoringContext, std::shared_ptr<Math::FastMatrix<Score>> const& ctcScores) const {
    if (not scoringContext->requiresFinalize) {
        return;
    }

    // Nest-safe, so the outermost call of the recursion below owns the interval
    Core::StopWatch::Scope timer(prefixFinalizationTime_);

    if (scoringContext->labelSeq.empty()) {
        scoringContext->prefixScore = 0.0;

        // `timePrefixScores` stores one entry per real CTC frame; there is no separate virtual predecessor entry.
        // For the empty prefix, the score after frame t is the cumulative blank score over frames 0, ..., t.
        // The non-blank ending score stays at infinity because the empty prefix cannot end in a non-blank label.

        auto timePrefixScores = std::make_shared<std::vector<CtcPrefixScoringContext::PrefixScore>>();
        timePrefixScores->resize(ctcScores->nColumns());

        Score cumulativeBlankScore = 0.0;
        for (size_t t = 0ul; t < ctcScores->nColumns(); ++t) {
            cumulativeBlankScore += ctcScores->at(blankIndex_, t);
            timePrefixScores->at(t).blankEndingScore = cumulativeBlankScore;
        }

        scoringContext->timePrefixScores = timePrefixScores;
    }
    else {
        // Set `prefixScore` via parent. Parent may also need to be finalized before (resulting in recursion).
        auto parent = Core::ref(dynamic_cast<const CtcPrefixScoringContext*>(scoringContext->parent.get()));
        verify(parent);
        finalizeScoringContext(parent, ctcScores);
        scoringContext->prefixScore = extendedPrefixScore(parent, scoringContext->labelSeq.back(), ctcScores);

        // We are given stored scores for the parent prefix [..., a] after each real CTC frame t = 0, ..., T - 1,
        // and compute stored scores for the extended prefix [..., a, b] over the same frame indices.
        // Frame 0 is handled explicitly below. For frames t >= 1, the recurrence is:
        // PrefixScore_t([..., a, b], blank) = LogSumExp(
        //                                          PrefixScore_{t-1}([..., a, b], blank) + CTCScore_t(blank),
        //                                          PrefixScore_{t-1}([..., a, b], nonblank) + CTCScore_t(blank)
        //                                     )
        // and
        // PrefixScore_t([..., a, b], nonblank) = LogSumExp(
        //                                            PrefixScore_{t-1}([..., a], blank) + CTCScore_t(b),
        //                                            PrefixScore_{t-1}([..., a, b], nonblank) + CTCScore_t(b),
        //                                           [PrefixScore_{t-1}([..., a], nonblank) + CTCScore_t(b) only if a != b]
        //                                        )
        auto const& timePrefixScores    = parent->timePrefixScores;
        auto        extTimePrefixScores = std::make_shared<std::vector<CtcPrefixScoringContext::PrefixScore>>();
        auto        nextToken           = scoringContext->labelSeq.back();
        verify(timePrefixScores);

        extTimePrefixScores->resize(timePrefixScores->size());
        if (not extTimePrefixScores->empty() and scoringContext->labelSeq.size() == 1) {
            extTimePrefixScores->at(0).nonBlankEndingScore = ctcScores->at(nextToken, 0);
        }

        for (size_t t = 1ul; t < ctcScores->nColumns(); ++t) {
            Score& blankEndingScore    = extTimePrefixScores->at(t).blankEndingScore;
            Score& nonBlankEndingScore = extTimePrefixScores->at(t).nonBlankEndingScore;

            blankEndingScore    = extTimePrefixScores->at(t - 1).totalScore() + ctcScores->at(blankIndex_, t);
            nonBlankEndingScore = extTimePrefixScores->at(t - 1).nonBlankEndingScore;  // Label loop
            if (scoringContext->labelSeq.size() >= 2 and nextToken == scoringContext->labelSeq[scoringContext->labelSeq.size() - 2]) {
                // If the last label is equal to the one before it, there must be a blank in between, i.e., the prefix must not end at non-blank at t-1
                nonBlankEndingScore = Math::scoreSum(nonBlankEndingScore, timePrefixScores->at(t - 1).blankEndingScore);  // Blank-to-label
            }
            else {
                // If the last two labels are different, the prefix can end in both blank or non-blank
                nonBlankEndingScore = Math::scoreSum(nonBlankEndingScore, timePrefixScores->at(t - 1).totalScore());  // Blank-to-label or label-to-label
            }
            nonBlankEndingScore += ctcScores->at(nextToken, t);
        }

        scoringContext->timePrefixScores = extTimePrefixScores;
    }

    scoringContext->requiresFinalize = false;
}

}  // namespace Nn
