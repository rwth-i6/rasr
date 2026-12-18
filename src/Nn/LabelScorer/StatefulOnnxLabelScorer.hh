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

#ifndef STATEFUL_ONNX_LABEL_SCORER_HH
#define STATEFUL_ONNX_LABEL_SCORER_HH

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
 * Scoring context consisting of a hidden state.
 * Assumes that two hidden states are equal if and only if they were created
 * from the same label history. The history is a `BoundedLabelHistory`: only its most recent
 * `exact-history-length` labels are compared exactly, older labels by a 64-bit hash.
 */
struct OnnxHiddenStateScoringContext : public ScoringContext {
    BoundedLabelHistory              labelHistory;  // Used for hashing
    mutable Onnx::OnnxNamedValuesRef hiddenState;
    mutable bool                     requiresFinalize;

    OnnxHiddenStateScoringContext();
    OnnxHiddenStateScoringContext(BoundedLabelHistory labelHistory, Onnx::OnnxNamedValuesRef state, bool requiresFinalize);

    bool   isEqual(ScoringContextRef const& other) const override;
    size_t hash() const override;
};

typedef Core::Ref<OnnxHiddenStateScoringContext const> OnnxHiddenStateScoringContextRef;

/*
 * Label Scorer that performs scoring by forwarding hidden states through an ONNX model.
 * This Label Scorer requires three ONNX models:
 *  - A State Initializer which produces the hidden states for the first step (optionally based on the input sequence)
 *  - A State Updater which produces updated hidden states based on the previous hidden states and optionally also the input sequence and the next token
 *  - A Scorer which computes scores based on the hidden states
 *
 * The models themselves as well as the mapping between their inputs/outputs and the hidden states are
 * handled by `Onnx::OnnxInitUpdateScoreBundle`; see there for the metadata convention that the models have to follow.
 *
 * A common use case for this Label Scorer would be an AED model with cross-attention over the encoder output.
 * Since the encoder state inputs are optional, it can also be used for stateful language models without acoustic input.
 *
 * Note: This LabelScorer is similar to the `StatefulTransducerOnnxLabelScorer`. The difference is that in this it is assumed that the
 * input features are processed into the hidden states and they are not directly fed into the scorer. For this, the state initializer
 * and updater here also take input features in addition to tokens.
 */
class StatefulOnnxLabelScorer : public BufferedLabelScorer {
public:
    StatefulOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~StatefulOnnxLabelScorer() = default;

    // Returns an empty-history context; its hidden state is computed lazily by the state initializer
    Core::Expected<ScoringContextRef> getInitialScoringContext() override;

    // Append the new token to the label sequence; does not update the hidden-state. This is only done once the scoringContext is used for scoring again.
    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

    // Add a single input feature to buffer
    Core::Status addInput(DataView const& input) override;

protected:
    void resetInternal() override;

    // Update hidden state, run scorer and get an accessor for the output score vector
    Core::Expected<std::optional<ScoreAccessorRef>> computeScoreAccessor(ScoringContextRef scoringContext) override;

    // Update hidden states (batched), run scorers (batched) and get accessor for the output score vectors
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;
    size_t                                                       getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    using Precursor = BufferedLabelScorer;

    static const Core::ParameterBool paramBlankUpdatesHistory;
    static const Core::ParameterBool paramSilenceUpdatesHistory;
    static const Core::ParameterBool paramLoopUpdatesHistory;
    static const Core::ParameterInt  paramMaxBatchSize;
    static const Core::ParameterInt  paramMaxCachedScores;
    static const Core::ParameterInt  paramExactHistoryLength;

    bool   blankUpdatesHistory_;
    bool   silenceUpdatesHistory_;
    bool   loopUpdatesHistory_;
    size_t maxBatchSize_;
    size_t exactHistoryLength_;

    Onnx::OnnxInitUpdateScoreBundle initUpdateScoreBundle_;

    Onnx::OnnxNamedValuesRef initialHiddenState_;

    std::string initializerEncoderStatesName_;
    std::string initializerEncoderStatesSizeName_;

    std::string updaterEncoderStatesName_;
    std::string updaterEncoderStatesSizeName_;
    std::string updaterTokenName_;

    // Store the onnx values with all encoder states and lengths inside so that it doesn't have to be recomputed every time
    Onnx::Value encoderStatesValue_;
    Onnx::Value encoderStatesSizeValue_;

    // Preparing the session inputs that are not hidden states and moving hidden states between the
    // caches and the batches. The session times and the marshalling done inside `initUpdateScoreBundle_`
    // are tracked there.
    Core::StopWatch stateMarshallingTime_;
    Core::StopWatch contextPreparationTime_;

    Core::FIFOCache<OnnxHiddenStateScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq> scoreCache_;
    Core::FIFOCache<OnnxHiddenStateScoringContextRef, Onnx::OnnxNamedValuesRef, ScoringContextHash, ScoringContextEq>            stateCache_;

    // Hidden states that have been looked up or computed during one `computeScoreAccessors` call.
    // Unlike the state cache, entries can't be evicted while the call still needs them.
    using ResolvedStateMap = std::unordered_map<OnnxHiddenStateScoringContextRef, Onnx::OnnxNamedValuesRef, ScoringContextHash, ScoringContextEq>;
    // Same for the score vectors and the score cache
    using ResolvedScoreMap = std::unordered_map<OnnxHiddenStateScoringContextRef, std::shared_ptr<std::vector<Score>>, ScoringContextHash, ScoringContextEq>;

    // Forward a batch of scoringContexts through the ONNX scorer model and put the resulting scores into the score cache
    // and into `resolvedScores`
    Core::Status cacheScores(std::vector<OnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap const& resolvedStates, ResolvedScoreMap& resolvedScores);

    // Computes new hidden state based on previous hidden state and next token with batched state-updater call
    Core::Expected<std::vector<Onnx::OnnxNamedValuesRef>> updatedHiddenStates(std::vector<Onnx::OnnxNamedValuesRef> const& hiddenStatesBatch, std::vector<s32> nextTokensBatch);

    // Compute updated states for all non-finalized scoring contexts whose state isn't resolved yet and put them into the
    // state cache and into `resolvedStates`
    Core::Status cacheStates(std::vector<OnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap& resolvedStates);

    // Since the hidden-state matrix depends on the encoder time axis, we cannot create properly create hidden-states until all encoder states have been passed.
    // So getInitialScoringContext sets the initial hidden-state to a sentinel value (empty Ref) and when other functions such as `extendedScoringContext` and `getScoresWithTime`
    // encounter this sentinel value they call `computeInitialHiddenState` instead to get a usable hidden-state.
    Core::Expected<Onnx::OnnxNamedValuesRef> computeInitialHiddenState();

    // Whether the ONNX models take the encoder states as input
    bool usesEncoderStates() const;

    void setupEncoderStatesValue();
    void setupEncoderStatesSizeValue();

    void logScoringBreakdown() const override;
};

}  // namespace Nn

#endif  // STATEFUL_ONNX_LABEL_SCORER_HH
