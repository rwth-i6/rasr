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

#ifndef FIXED_CONTEXT_ONNX_LABEL_SCORER_HH
#define FIXED_CONTEXT_ONNX_LABEL_SCORER_HH

#include <Onnx/Model.hh>

#include "BufferedLabelScorer.hh"
#include "ModelCache.hh"

namespace Nn {

/*
 * Label Scorer that performs scoring by forwarding some form of acoustic input together with a
 * fixed-size sequence of history tokens through an ONNX model.
 * A common use case would be a neural transducer model with a fixed-size history.
 *
 * The acoustic input can be given to the ONNX model in one of two ways, depending on
 * which inputs are mapped in the model's ONNX I/O spec:
 *  - "input-feature": only the single input feature at the hypothesis' current timestep
 *    is fed in, re-selected on every scoring call. This works incrementally as features
 *    arrive.
 *  - "encoder-states"/"encoder-states-size": the complete input sequence collected so far
 *    is fed in as one tensor, together with its length. Since this requires the whole
 *    sequence, scoring only starts once all features of the segment have been passed
 *    (i.e. after `signalNoMoreFeatures`), and the input buffer is never trimmed.
 * Both can also be mapped at once, in which case the model receives both the current
 * frame and the full sequence. If neither is mapped, the model is history-only (e.g. a
 * feed-forward language model): features are then neither buffered nor waited for.
 *
 * Multiple segments are supported unless the model takes the whole encoder-states sequence. By default, contexts are
 * batched per input feature (i.e. per segment and timestep). With `stack-input-features`, contexts with different
 * input features (e.g. of different segments in multi-segment search) are batched together and their input features
 * are stacked to shape [B, F]. This requires a dynamic batch dimension of the input feature.
 */
class FixedContextOnnxLabelScorer : public BufferedLabelScorer {
public:
    FixedContextOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~FixedContextOnnxLabelScorer() = default;

    // Add a single input feature to the buffer of the segment
    Core::Status addSegmentInput(SegmentId segment, DataView const& input) override;

    // Not supported with the whole encoder-states sequence as input (it is kept for the default segment only)
    bool supportsMultipleSegments() const override;

    // Initial scoring context contains step 0 and a history vector filled with the start label index
    Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment) override;

    // Remove buffered inputs and cached scores of the segment
    void removeSegment(SegmentId segment) override;

    // May increment the step by 1 (except for vertical transitions) and may append the next token to the
    // history label sequence depending on the transition type and whether loops/blanks update the history
    // or not
    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

    // Clean up input buffer as well as cached score vectors that are no longer needed
    void cleanupCaches(Core::CollapsedVector<ScoringContextRef> const& activeContexts) override;

protected:
    // Clear feature buffer and cached scores
    void resetInternal() override;
    void resetStatisticsInternal() override;

    // If scores for the given scoring contexts are not yet cached, prepare and run an ONNX session to
    // compute the scores and cache them
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;

    // Uses `computeScoreAccessors` internally with some wrapping for vector packing/expansion
    Core::Expected<std::optional<ScoreAccessorRef>> computeScoreAccessor(ScoringContextRef scoringContext) override;
    size_t                                          getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    using Precursor = BufferedLabelScorer;

    static const Core::ParameterInt  paramStartLabelIndex;
    static const Core::ParameterInt  paramHistoryLength;
    static const Core::ParameterBool paramBlankUpdatesHistory;
    static const Core::ParameterBool paramSilenceUpdatesHistory;
    static const Core::ParameterBool paramLoopUpdatesHistory;
    static const Core::ParameterBool paramVerticalLabelTransition;
    static const Core::ParameterInt  paramMaxBatchSize;
    static const Core::ParameterBool paramStackInputFeatures;

    size_t startLabelIndex_;
    size_t historyLength_;
    bool   blankUpdatesHistory_;
    bool   silenceUpdatesHistory_;
    bool   loopUpdatesHistory_;
    bool   verticalLabelTransition_;
    size_t maxBatchSize_;
    bool   stackInputFeatures_;

    std::shared_ptr<Onnx::Model> onnxModel_;

    std::string inputFeatureName_;
    std::string encoderStatesName_;
    std::string encoderStatesSizeName_;
    std::string historyName_;
    std::string scoresName_;

    // Which acoustic input the ONNX model takes, derived from the inputs mapped in its io-map.
    // If neither is set, the model is history-only (e.g. a feed-forward LM) and features are neither buffered nor waited for.
    bool usesCurrentFeature_;  // "input-feature": the feature at the context's step, so contexts are grouped by step
    bool usesAllFeatures_;     // "encoder-states" (optionally with "encoder-states-size"): the whole segment, so the buffer is kept and scoring waits for its end

    // Store the onnx values with all encoder states and lengths inside so that it doesn't have to be recomputed every time
    Onnx::Value encoderStatesValue_;
    Onnx::Value encoderStatesSizeValue_;

    Core::StopWatch onnxSessionTime_;
    // Building the batched session inputs (incl. encoder states) and copying the resulting scores into the cache
    Core::StopWatch tensorMarshallingTime_;
    Core::StopWatch contextPreparationTime_;

    // Keyed by `cacheKey` of the scoring contexts
    std::unordered_map<SeqStepScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq> scoreCache_;

    // Without a per-frame input-feature the step doesn't affect the scores, so it is dropped from the cache key
    SeqStepScoringContextRef cacheKey(SeqStepScoringContextRef const& scoringContext) const;

    // Forward a batch of histories through the ONNX model and put the resulting scores into the score cache
    // If a per-frame input-feature is used, all histories in the batch must be based on the same segment and timestep
    // unless input features are stacked
    Core::Status forwardBatch(std::vector<SeqStepScoringContextRef> const& scoringContextBatch);

    // Set up encoderStatesValue_/encoderStatesSizeValue_ from the full input buffer, unless already cached
    void setupEncoderStatesValue();
    void setupEncoderStatesSizeValue();

    void logScoringBreakdown() const override;
};

}  // namespace Nn

#endif  // FIXED_CONTEXT_ONNX_LABEL_SCORER_HH
