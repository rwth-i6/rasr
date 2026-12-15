/** Copyright 2025 RWTH Aachen University. All rights reserved.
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

#ifndef COMBINE_LABEL_SCORER_HH
#define COMBINE_LABEL_SCORER_HH

#include "LabelScorer.hh"
#include "ModelCache.hh"
#include "ScaledLabelScorer.hh"

namespace Nn {

/*
 * Performs log-linear combination of multiple sub-label-scorers, assuming
 * that the sub-scorers have the same label alphabet, i.e.
 * combined_score(request) = sum_i { score_i(request) * scale_i }
 * The assigned timeframe is the maximum over the sub-timeframes, i.e.
 * combined_timeframe(request) = max_i { timeframe_i(request) }
 */
class CombineLabelScorer : public LabelScorer {
public:
    static Core::ParameterInt paramNumLabelScorers;

    CombineLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~CombineLabelScorer() = default;

    // Return the number of sub-scorers
    size_t numSubScorers() const;

    // Return the sub-scorer at `index`
    Core::Ref<ScaledLabelScorer> getSubScorer(size_t index) const;

    // Forwarded to the combined scorers; combining itself accumulates no statistics
    void logStatistics() const override;

    // Reset the statistics of all sub-scorers
    void resetStatistics() override;

    // Forward signal to all sub-scorers
    Core::Status signalNoMoreFeatures() override;

    // Combine initial ScoringContexts from all sub-scorers
    Core::Expected<ScoringContextRef> getInitialScoringContext() override;

    // Combine extended ScoringContexts from all sub-scorers
    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

    // Cleanup all sub-scorers
    void cleanupCaches(Core::CollapsedVector<ScoringContextRef> const& activeContexts) override;

    // Add input to all sub-scorers
    Core::Status addInput(DataView const& input) override;

    // Add inputs to all sub-scorers
    virtual Core::Status addInputs(DataView const& input, size_t nTimesteps) override;

    // Reset all sub-scorers
    void reset() override;

    // Multi-segment functions are forwarded to the sub-scorers; supported if all of them support multiple segments
    bool                              supportsMultipleSegments() const override;
    void                              addSegment(SegmentId segment) override;
    void                              removeSegment(SegmentId segment) override;
    Core::Status                      signalNoMoreSegmentFeatures(SegmentId segment) override;
    Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment) override;
    Core::Status                      addSegmentInput(SegmentId segment, DataView const& input) override;
    Core::Status                      addSegmentInputs(SegmentId segment, DataView const& input, size_t nTimesteps) override;

    // Get accessor that returns score-sum of all sub-scorers
    Core::Expected<std::optional<ScoreAccessorRef>> getScoreAccessor(ScoringContextRef scoringContext) override;

    // Get accessors that return score-sums of all sub-scorers
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> getScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;

private:
    using Precursor = LabelScorer;

    std::vector<Core::Ref<ScaledLabelScorer>> scorers_;
};

}  // namespace Nn

#endif  // COMBINE_LABEL_SCORER_HH
