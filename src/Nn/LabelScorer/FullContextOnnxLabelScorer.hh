/** Copyright 2026 RWTH Aachen University. All rights reserved.
 *
 * Licensed under the RWTH ASR License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.hltpr.rwth-aachen.de/rwth-asr/rwth-asr-license.html
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FULL_CONTEXT_ONNX_LABEL_SCORER_HH
#define FULL_CONTEXT_ONNX_LABEL_SCORER_HH

#include <Onnx/DeviceCachedValue.hh>
#include <Onnx/Model.hh>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "BufferedLabelScorer.hh"
#include "ModelCache.hh"

namespace Nn {

/*
 * Label scorer that forwards the complete label history together with some form of
 * acoustic input through a single ONNX model.
 *
 * This is stateless with respect to the ONNX model: the full history is supplied
 * as input on every scoring call. Unlike FixedContextOnnxLabelScorer, the history
 * is never truncated.
 *
 * Since histories in a batch can have different lengths, the "history" input is padded
 * to the longest one in the batch and the "history-size" input tells the model the true
 * length of each entry, so the model itself is responsible for handling the padding
 * correctly (e.g. via masking).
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
 */
class FullContextOnnxLabelScorer : public BufferedLabelScorer {
public:
    FullContextOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~FullContextOnnxLabelScorer() = default;

    // Add a single input feature to the buffer
    Core::Status addInput(DataView const& input) override;

    // Initial scoring context contains step 0 and a single start-label-index as history
    Core::Expected<ScoringContextRef> getInitialScoringContext() override;

    // May increment the step by 1 (except for vertical transitions) and may append the next token to the
    // history label sequence depending on the transition type and whether loops/blanks update the history
    // or not
    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

    // Clean up input buffer as well as cached score vectors that are no longer needed
    void cleanupCaches(Core::CollapsedVector<ScoringContextRef> const& activeContexts) override;

protected:
    // Clear feature buffer and cached scores
    void resetInternal() override;

    // If scores for the given scoring contexts are not yet cached, prepare and run an ONNX session to
    // compute the scores and cache them
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;

    // Uses `computeScoreAccessors` internally with some wrapping for vector packing/expansion
    Core::Expected<std::optional<ScoreAccessorRef>> computeScoreAccessor(ScoringContextRef scoringContext) override;
    size_t                                          getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    using Precursor = BufferedLabelScorer;

    static const Core::ParameterInt  paramStartLabelIndex;
    static const Core::ParameterBool paramBlankUpdatesHistory;
    static const Core::ParameterBool paramSilenceUpdatesHistory;
    static const Core::ParameterBool paramLoopUpdatesHistory;
    static const Core::ParameterBool paramVerticalLabelTransition;
    static const Core::ParameterInt  paramMaxBatchSize;

    size_t startLabelIndex_;
    bool   blankUpdatesHistory_;
    bool   silenceUpdatesHistory_;
    bool   loopUpdatesHistory_;
    bool   verticalLabelTransition_;
    size_t maxBatchSize_;

    std::shared_ptr<Onnx::Model> onnxModel_;

    std::string inputFeatureName_;
    std::string encoderStatesName_;
    std::string encoderStatesSizeName_;
    std::string historyName_;
    std::string historySizeName_;
    std::string scoresName_;

    // Which acoustic input the ONNX model takes, derived from the inputs mapped in its io-map.
    // If neither is set, the model is history-only (e.g. a feed-forward LM) and features are neither buffered nor waited for.
    bool usesCurrentFeature_;  // "input-feature": the feature at the context's step, so contexts are grouped by step
    bool usesAllFeatures_;     // "encoder-states" (optionally with "encoder-states-size"): the whole segment, so the buffer is kept and scoring waits for its end

    // Store the onnx values with all encoder states and lengths inside so that it doesn't have to be recomputed every time
    // The encoder states are passed to the session runs as views to avoid copies (and copied only once to the device of a session on a device, e.g. CUDA)
    Onnx::DeviceCachedValue encoderStatesValue_;
    Onnx::Value             encoderStatesSizeValue_;

    Core::StopWatch onnxSessionTime_;
    // Building the batched session inputs (incl. encoder states and padded histories) and copying the resulting scores into the cache
    Core::StopWatch tensorMarshallingTime_;
    Core::StopWatch contextPreparationTime_;

    // Keyed by `cacheKey` of the scoring contexts
    std::unordered_map<SeqStepScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq> scoreCache_;

    // Without a per-frame input-feature the step doesn't affect the scores, so it is dropped from the cache key
    SeqStepScoringContextRef cacheKey(SeqStepScoringContextRef const& scoringContext) const;

    // Forward a batch of histories through the ONNX model and put the resulting scores into the score cache.
    // The history tensor is padded to the longest one and history-size contains the true length of each entry.
    // If a per-frame input-feature is used, all histories in the batch must be based on the same timestep.
    Core::Status forwardBatch(std::vector<SeqStepScoringContextRef> const& scoringContextBatch);

    // Set up encoderStatesValue_/encoderStatesSizeValue_ from the full input buffer, unless already cached
    Core::Status setupEncoderStatesValue();
    void         setupEncoderStatesSizeValue();

    void logScoringBreakdown() const override;
};

}  // namespace Nn

#endif  // FULL_CONTEXT_ONNX_LABEL_SCORER_HH
