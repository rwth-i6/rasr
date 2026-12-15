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

#ifndef STATEFUL_TRANSDUCER_ONNX_LABEL_SCORER_HH
#define STATEFUL_TRANSDUCER_ONNX_LABEL_SCORER_HH

#include <optional>
#include <unordered_map>

#include <Core/Component.hh>
#include <Core/Configuration.hh>
#include <Core/FIFOCache.hh>
#include <Core/ReferenceCounting.hh>
#include <Mm/FeatureScorer.hh>
#include <Onnx/OnnxInitUpdateScoreBundle.hh>
#include <Speech/Feature.hh>

#include "BufferedLabelScorer.hh"
#include "ModelCache.hh"
#include "ScoringContext.hh"

namespace Nn {

/*
 * Scoring context consisting of a hidden state and a step.
 * Assumes that two hidden states are equal if and only if they were created
 * from the same label history.
 */
struct StepOnnxHiddenStateScoringContext : public ScoringContext {
    Speech::TimeframeIndex           currentStep;
    std::vector<LabelIndex>          labelSeq;  // Used for hashing
    mutable Onnx::OnnxNamedValuesRef hiddenState;
    mutable bool                     requiresFinalize;

    StepOnnxHiddenStateScoringContext();
    StepOnnxHiddenStateScoringContext(Speech::TimeframeIndex step, std::vector<LabelIndex> const& labelSeq, Onnx::OnnxNamedValuesRef state, bool requiresFinalize);

    bool   isEqual(ScoringContextRef const& other) const override;
    size_t hash() const override;
};

typedef Core::Ref<const StepOnnxHiddenStateScoringContext> StepOnnxHiddenStateScoringContextRef;

/*
 * Hash and equality of `StepOnnxHiddenStateScoringContext`s that only consider the label sequence and ignore the step.
 * Used for caching hidden states, which only depend on the label sequence.
 */
struct LabelSeqHash {
    size_t operator()(StepOnnxHiddenStateScoringContextRef const& scoringContext) const {
        return labelSeqHash(scoringContext->labelSeq);
    }
};

struct LabelSeqEq {
    bool operator()(StepOnnxHiddenStateScoringContextRef const& lhs, StepOnnxHiddenStateScoringContextRef const& rhs) const {
        return labelSeqEqual(lhs->labelSeq, rhs->labelSeq);
    }
};

/*
 * Label Scorer that performs scoring by forwarding hidden states through an ONNX model.
 * This Label Scorer requires three ONNX models:
 *  - A State Initializer which produces the hidden states for the first step
 *  - A State Updater which produces updated hidden states based on the previous hidden states and the next token
 *  - A Scorer which computes scores based on the current input feature and the hidden states
 *
 * The models themselves as well as the mapping between their inputs/outputs and the hidden states are
 * handled by `Onnx::OnnxInitUpdateScoreBundle`; see there for the metadata convention that the models have to follow.
 *
 * A common use case for this Label Scorer would be a Transducer model with unlimited context.
 *
 * Note: This LabelScorer is similar to the `StatefulOnnxLabelScorer`. The difference is that in this one the ScoringContext also
 * contains the current step and the input feature at the current step is fed to the Scorer. Furthermore, the state initializer
 * and updater here only take tokens and no input features.
 *
 * Multiple segments: caches are kept per segment and contexts are batched per segment and timestep.
 */
class StatefulTransducerOnnxLabelScorer : public BufferedLabelScorer {
    using Precursor = BufferedLabelScorer;

    static const Core::ParameterBool paramBlankUpdatesHistory;
    static const Core::ParameterBool paramSilenceUpdatesHistory;
    static const Core::ParameterBool paramLoopUpdatesHistory;
    static const Core::ParameterBool paramVerticalLabelTransition;
    static const Core::ParameterInt  paramMaxBatchSize;
    static const Core::ParameterInt  paramMaxCachedScores;

public:
    StatefulTransducerOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~StatefulTransducerOnnxLabelScorer() = default;

    Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment) override;

    // Create or remove buffered inputs and caches of the segment
    void addSegment(SegmentId segment) override;
    void removeSegment(SegmentId segment) override;

    // Append the new token to the label sequence; does not update the hidden-state. This is only done once the scoringContext is used for scoring again.
    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

protected:
    void resetInternal() override;
    void resetStatisticsInternal() override;

    // Update hidden state, run scorer and get an accessor for the output score vector
    Core::Expected<std::optional<ScoreAccessorRef>> computeScoreAccessor(ScoringContextRef scoringContext) override;

    // Update hidden states (batched), run scorers (batched) and get accessor for the output score vectors
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;

    size_t getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    // Hidden states that have been looked up or computed during one `computeScoreAccessors` call.
    // Unlike the state cache, entries can't be evicted while the call still needs them.
    using ResolvedStateMap = std::unordered_map<StepOnnxHiddenStateScoringContextRef, Onnx::OnnxNamedValuesRef, LabelSeqHash, LabelSeqEq>;
    // Same for the score vectors and the score cache
    using ResolvedScoreMap = std::unordered_map<StepOnnxHiddenStateScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq>;

    // Forward a batch of scoringContexts through the ONNX scorer model and put the resulting scores into the score cache
    // and into `resolvedScores`
    Core::Status cacheScores(std::vector<StepOnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap const& resolvedStates, ResolvedScoreMap& resolvedScores);

    // Computes new hidden state based on previous hidden state and next token with batched state-updater call
    Core::Expected<std::vector<Onnx::OnnxNamedValuesRef>> updatedHiddenStates(std::vector<Onnx::OnnxNamedValuesRef> const& hiddenStatesBatch, std::vector<s32> nextTokensBatch);

    // Compute updated states for all non-finalized scoring contexts whose state isn't resolved yet and put them into the
    // state cache and into `resolvedStates`
    Core::Status cacheStates(std::vector<StepOnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap& resolvedStates);

    void logScoringBreakdown() const override;

    bool   blankUpdatesHistory_;
    bool   silenceUpdatesHistory_;
    bool   loopUpdatesHistory_;
    bool   verticalLabelTransition_;
    size_t maxBatchSize_;
    size_t maxCachedScores_;

    Onnx::OnnxInitUpdateScoreBundle initUpdateScoreBundle_;

    // Doesn't depend on the segment, so it is shared by the initial contexts of all segments
    Onnx::OnnxNamedValuesRef initialHiddenState_;

    std::string scorerInputFeatureName_;
    std::string updaterTokenName_;

    // Preparing the input-feature and token session inputs and moving hidden states between the caches
    // and the batches. The session times and the marshalling done inside `initUpdateScoreBundle_` are tracked there.
    Core::StopWatch stateMarshallingTime_;
    Core::StopWatch contextPreparationTime_;

    struct SegmentData {
        Core::FIFOCache<StepOnnxHiddenStateScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq> scoreCache;

        // Keyed by the label sequence only, since the hidden state doesn't depend on the step
        Core::FIFOCache<StepOnnxHiddenStateScoringContextRef, Onnx::OnnxNamedValuesRef, LabelSeqHash, LabelSeqEq> stateCache;

        SegmentData(size_t maxCachedScores);
    };

    std::unordered_map<SegmentId, SegmentData> segmentData_;

    // Data of the segment, created if it doesn't exist yet
    SegmentData& segmentData(SegmentId segment);
};

}  // namespace Nn

#endif  // STATEFUL_TRANSDUCER_ONNX_LABEL_SCORER_HH
