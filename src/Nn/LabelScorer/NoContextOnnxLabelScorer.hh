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

#ifndef NO_CONTEXT_ONNX_LABEL_SCORER_HH
#define NO_CONTEXT_ONNX_LABEL_SCORER_HH

#include <Onnx/Model.hh>

#include "BufferedLabelScorer.hh"
#include "ModelCache.hh"

namespace Nn {

/*
 * A LabelScorer that computes scores by forwarding only the input feature at the current timestep through an ONNX model,
 * without any label history.
 * This is suitable for example for CTC outputs consisting of a linear layer + -log_softmax activation.
 *
 * If the CTC output is the only output, the encoder and output layer can be put together into an "encoder-only" label scorer.
 * However, when the CTC output is one of several outputs based on a shared encoder, the CTC output head must be separated
 * from the encoder. The NoContextOnnxLabelScorer can be used for this purpose.
 *
 * With `max-batch-size` > 1, the inputs of several contexts (e.g. of different segments in multi-segment search)
 * are stacked and forwarded in one session run. This requires a dynamic batch dimension of the input feature.
 */
class NoContextOnnxLabelScorer : public BufferedLabelScorer {
public:
    static const Core::ParameterInt paramMaxBatchSize;

    NoContextOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~NoContextOnnxLabelScorer() = default;

    // Initial scoring context contains step 0
    Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment) override;

    // Remove buffered inputs and cached scores of the segment
    void removeSegment(SegmentId segment) override;

    // Increment the step by 1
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
    size_t                          getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    using Precursor = BufferedLabelScorer;

    size_t maxBatchSize_;

    std::shared_ptr<Onnx::Model> onnxModel_;

    std::string inputFeatureName_;
    std::string scoresName_;

    Core::StopWatch onnxSessionTime_;

    std::unordered_map<StepScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq> scoreCache_;

    void logScoringBreakdown() const override;

    Core::Status forwardContext(StepScoringContextRef const& scoringContext);

    // Forward the inputs of a batch of contexts at once by stacking them
    Core::Status forwardBatch(std::vector<StepScoringContextRef> const& scoringContextBatch);
};

}  // namespace Nn

#endif  // NO_CONTEXT_ONNX_LABEL_SCORER_HH
