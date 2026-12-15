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

#include "LabelScorer.hh"

#include <Core/XmlStream.hh>

namespace Nn {

/*
 * =============================
 * === LabelScorer =============
 * =============================
 */
LabelScorer::LabelScorer(Core::Configuration const& config, TransitionPresetType defaultPreset)
        : Core::Component(config),
          enabledTransitions_(config, defaultPreset) {
}

Core::Status LabelScorer::addInputs(DataView const& input, size_t nTimesteps) {
    auto featureSize = input.size() / nTimesteps;
    for (size_t t = 0ul; t < nTimesteps; ++t) {
        TRY(addInput({input, featureSize, t * featureSize}));
    }
    return Core::Status();
}

TransitionSet LabelScorer::enabledTransitions() const {
    return enabledTransitions_;
}

bool LabelScorer::supportsMultipleSegments() const {
    return false;
}

void LabelScorer::addSegment(SegmentId segment) {
    reset();
}

void LabelScorer::removeSegment(SegmentId segment) {
}

Core::Status LabelScorer::signalNoMoreSegmentFeatures(SegmentId segment) {
    return signalNoMoreFeatures();
}

Core::Expected<ScoringContextRef> LabelScorer::getInitialSegmentScoringContext(SegmentId segment) {
    return getInitialScoringContext();
}

Core::Status LabelScorer::addSegmentInput(SegmentId segment, DataView const& input) {
    return addInput(input);
}

Core::Status LabelScorer::addSegmentInputs(SegmentId segment, DataView const& input, size_t nTimesteps) {
    if (not supportsMultipleSegments()) {
        return addInputs(input, nTimesteps);
    }
    auto featureSize = input.size() / nTimesteps;
    for (size_t t = 0ul; t < nTimesteps; ++t) {
        if (auto status = addSegmentInput(segment, {input, featureSize, t * featureSize}); not status.ok()) {
            return status;
        }
    }
    return Core::Status();
}

/*
 * =============================
 * === StatTrackingLabelScorer =
 * =============================
 */
StatTrackingLabelScorer::StatTrackingLabelScorer(Core::Configuration const& config, TransitionPresetType defaultPreset)
        : Core::Component(config),
          LabelScorer(config, defaultPreset),
          statisticsChannel_(config, "statistics") {
}

void StatTrackingLabelScorer::reset() {
    resetStatistics();
    resetInternal();
}

void StatTrackingLabelScorer::resetStatistics() {
    scoringTime_.reset();
    lazyScoringTime_.reset();
    numScoreAccessorsRequested_ = 0ul;
    numScoreAccessorsComputed_  = 0ul;
    resetStatisticsInternal();
}

void StatTrackingLabelScorer::logStatistics() const {
    if (not statisticsChannel_.isOpen()) {
        return;
    }

    statisticsChannel_ << Core::XmlOpen("label-scorer-statistics") + Core::XmlAttribute("component", fullName());
    statisticsChannel_ << Core::XmlOpen("scoring-time") + Core::XmlAttribute("unit", "milliseconds") + Core::XmlAttribute("total", scoringTime_.elapsedMilliseconds() + lazyScoringTime_.elapsedMilliseconds());
    logScoringBreakdown();
    statisticsChannel_ << Core::XmlClose("scoring-time");
    logAdditionalStatistics();
    statisticsChannel_ << Core::XmlFull("num-score-accessors-requested", numScoreAccessorsRequested_);
    statisticsChannel_ << Core::XmlFull("num-score-accessors-computed", numScoreAccessorsComputed_);
    statisticsChannel_ << Core::XmlClose("label-scorer-statistics");
}

Core::Expected<std::optional<ScoreAccessorRef>> StatTrackingLabelScorer::getScoreAccessor(ScoringContextRef scoringContext) {
    ++numScoreAccessorsRequested_;
    ++numScoreAccessorsComputed_;
    Core::StopWatch::Scope timer(scoringTime_);
    return computeScoreAccessor(scoringContext);
}

Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> StatTrackingLabelScorer::getScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    numScoreAccessorsRequested_ += scoringContexts.size();
    numScoreAccessorsComputed_ += scoringContexts.size();
    Core::StopWatch::Scope timer(scoringTime_);
    return computeScoreAccessors(scoringContexts);
}

Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> StatTrackingLabelScorer::computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors;
    scoreAccessors.reserve(scoringContexts.size());
    for (auto const& scoringContext : scoringContexts) {
        scoreAccessors.push_back(TRY(computeScoreAccessor(scoringContext)));
    }
    return scoreAccessors;
}

void StatTrackingLabelScorer::countUncomputedAccessors(size_t num) const {
    verify(num <= numScoreAccessorsComputed_);
    numScoreAccessorsComputed_ -= num;
}

}  // namespace Nn
