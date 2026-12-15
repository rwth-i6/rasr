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

#ifndef PREFIX_SPEECH_LM_ONNX_LABEL_SCORER_HH
#define PREFIX_SPEECH_LM_ONNX_LABEL_SCORER_HH

#include <optional>
#include <unordered_map>

#include <Core/FIFOCache.hh>
#include <Onnx/Model.hh>
#include <Onnx/PersistentInput.hh>

#include "BufferedLabelScorer.hh"
#include "ModelCache.hh"
#include "ScoringContext.hh"

namespace Tokenizer {
class AbstractTokenizer;
}  // namespace Tokenizer

namespace Nn {

/*
 * Scores of only some labels, sorted by label: e.g. the top-k labels that the step model selects itself
 * (`topk-scores` / `topk-indices` outputs)
 */
struct PrefixSpeechLmSparseScores {
    std::vector<LabelIndex> labels;
    std::vector<Score>      scores;
};

/*
 * Scores of one scoring context: the full distribution (initializer model, or step model without top-k outputs) or
 * only the top-k labels selected by the step model
 */
struct PrefixSpeechLmCachedScores {
    std::shared_ptr<std::vector<Score>>               dense;
    std::shared_ptr<PrefixSpeechLmSparseScores const> sparse;
    // With `plausibility-threshold`: the plausible labels of `dense`, provided as sparse scores
    std::shared_ptr<PrefixSpeechLmSparseScores const> plausible;
};

/*
 * Scoring context for prefix speech LMs.
 * `labelSeq` contains only labels emitted by search, not from the prompt and speech-embeddings.
 * `historyLength` contains the total LM cache length, including prompt and speech-embedding positions.
 * `scores` is only set where the scores can't be recomputed: for the initial context, whose prefill inputs are freed
 * afterwards, and once the parent is cut.
 * Hashing and equality operators are based only on the `labelSeq`.
 */
struct PrefixSpeechLmScoringContext : public ScoringContext {
    using StateManager = AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>;
    using HistoryState = StateManager::HistoryState;

    std::vector<LabelIndex>                               labelSeq;
    mutable size_t                                        historyLength;
    mutable Core::Ref<PrefixSpeechLmScoringContext const> parent;

    mutable std::shared_ptr<HistoryState> state;

    mutable std::optional<PrefixSpeechLmCachedScores> scores;

    PrefixSpeechLmScoringContext();
    PrefixSpeechLmScoringContext(std::vector<LabelIndex>&& labelSeq, size_t historyLength, Core::Ref<PrefixSpeechLmScoringContext const> parent, std::shared_ptr<HistoryState> state = {});

    bool   isEqual(ScoringContextRef const& other) const override;
    size_t hash() const override;
};

typedef Core::Ref<PrefixSpeechLmScoringContext const> PrefixSpeechLmScoringContextRef;

/*
 * LabelScorer for prefix speech LMs that first initialize with
 * [initial prompt tokens, speech encoder states in LM embedding space, suffix prompt tokens]
 * before scoring hypothesis tokens one-by-one as usual.
 *
 * The LabelScorer requires two ONNX models, one which takes the prompts and encoder states
 * to produce the initial states and score distribution and one which takes a new token and
 * existing states to output updated states and scores after incorporating the token.
 * The states are managed with a StateManager.
 *
 * The prompts are given either as text, which is tokenized with the configured tokenizer, or directly as token ids.
 * With `prefill-with-step-model`, a single combined model is used for both (one ONNX session, the LM weights only once):
 * it takes several new positions at once (tokens and/or vectors), and the prefill runs it twice per segment.
 *
 * Multiple segments: encoder states, the initial context and caches are kept per segment. The initializer runs
 * once per segment, step contexts of all segments are batched together.
 *
 * Activation steering (optional, combined prefill/step model only): if the step model has the inputs
 * "steering-table" (slots, K, F) and "steering-index" (batch), it adds the vectors of the slot of each batch entry to the
 * outputs of K of its layers. A steering matrix (K, F) can be set per segment (`setSteering`); each steered segment gets
 * its own slot, slot 0 stays zero (no steering). The table is kept in device memory and only uploaded again when it
 * changes. The prefill of a segment uses its slot, the search steps too if `steering-scope` is "all", else slot 0.
 */
class PrefixSpeechLmOnnxLabelScorer : public BufferedLabelScorer {
    using Precursor    = BufferedLabelScorer;
    using StateManager = AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>;
    using HistoryState = StateManager::HistoryState;

    static const Core::ParameterString    paramInitialPrompt;
    static const Core::ParameterString    paramSuffixPrompt;
    static const Core::ParameterIntVector paramInitialPromptLabels;
    static const Core::ParameterIntVector paramSuffixPromptLabels;
    static const Core::ParameterBool      paramBlankUpdatesHistory;
    static const Core::ParameterBool      paramSilenceUpdatesHistory;
    static const Core::ParameterBool      paramLoopUpdatesHistory;
    static const Core::ParameterBool      paramPrefillWithStepModel;
    static const Core::ParameterInt       paramMaxBatchSize;
    static const Core::ParameterInt       paramMaxCachedScores;
    static const Core::ParameterString    paramModelCacheKey;
    static const Core::ParameterInt       paramInputFeatureOffset;
    static const Core::ParameterInt       paramInputFeatureSize;
    static const Core::ParameterFloat     paramPlausibilityThreshold;
    static const Core::ParameterString    paramPromptGroup;
    static const Core::ParameterString    paramSteeringScope;

public:
    PrefixSpeechLmOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache);
    virtual ~PrefixSpeechLmOnnxLabelScorer() = default;

    void addSegment(SegmentId segment) override;
    void removeSegment(SegmentId segment) override;
    Core::Status addSegmentInput(SegmentId segment, DataView const& input) override;

    Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment) override;

    // Override the initial or suffix prompt of the config for the given segment (default: the segment of single-segment search).
    // Call after the segment was started (`enterSegment` / `addSegment`) and before its features are passed.
    void setInitialPrompt(std::vector<s32> const& prompt, SegmentId segment = defaultSegmentId);
    void setSuffixPrompt(std::vector<s32> const& prompt, SegmentId segment = defaultSegmentId);

    // Name of the prompt group (`prompt-group`, empty: the default group), see `paramPromptGroup`
    std::string const& promptGroup() const;

    // Activation steering of the segment: `vectors` (K * F values, row-major) are added to the outputs of the K steerable
    // layers of the step model (inputs "steering-table" / "steering-index"). Call after the segment was started and
    // before its features are passed, like the prompts.
    void setSteering(std::vector<f32> const& vectors, SegmentId segment = defaultSegmentId);
    // Whether the step model has steering inputs; the number of steerable layers K and the vector size F
    bool   supportsSteering() const;
    size_t numSteeringLayers() const;
    size_t steeringDim() const;

    Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) override;

protected:
    void resetInternal() override;
    void resetStatisticsInternal() override;

    Core::Expected<std::optional<ScoreAccessorRef>>              computeScoreAccessor(ScoringContextRef scoringContext) override;
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) override;
    // All inputs of a segment are needed for its prefill and none afterwards
    size_t getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const override;

private:
    using CachedScores = PrefixSpeechLmCachedScores;

    // Cache entry of the dense scores, with their plausible labels if `plausibility-threshold` is set
    CachedScores withPlausibleLabels(std::shared_ptr<std::vector<Score>> dense) const;

    struct SegmentData {
        Onnx::Value encoderStatesValue;
        Onnx::Value encoderStatesSizeValue;

        PrefixSpeechLmScoringContextRef initialContext;

        std::optional<std::vector<s32>> initialPrompt;  // Overrides of the prompts of the config
        std::optional<std::vector<s32>> suffixPrompt;

        size_t steeringSlot = 0ul;  // Slot in the steering table, 0: not steered

        Core::FIFOCache<PrefixSpeechLmScoringContextRef, CachedScores, ScoringContextHash, ScoringContextEq>                  scoreCache;
        Core::FIFOCache<PrefixSpeechLmScoringContextRef, std::shared_ptr<HistoryState>, ScoringContextHash, ScoringContextEq> stateCache;

        SegmentData(size_t maxCachedScores);
    };

    // Data of the segment, created if it doesn't exist yet
    SegmentData& segmentData(SegmentId segment);

    // Scores and states needed within one `computeScoreAccessors` call. They are held here from when they are looked up
    // or computed, since `FIFOCache::put` can evict cache entries before they are read back.
    struct ResolvedEntry {
        CachedScores                  scores;
        std::shared_ptr<HistoryState> state;
    };
    using ResolvedEntryMap = std::unordered_map<PrefixSpeechLmScoringContextRef, ResolvedEntry, ScoringContextHash, ScoringContextEq>;

    // Get the token ids of a prompt from either its text parameter (tokenized with `tokenizer`) or its label parameter.
    // `tokenizer` may be null if the text parameter is not set.
    std::vector<s32> getPromptLabels(Core::ParameterString const&        textParam,
                                     Core::ParameterIntVector const&     labelsParam,
                                     Tokenizer::AbstractTokenizer const* tokenizer) const;

    // Replace the escape sequences \n, \t, \r, \\ and \xHH in a text prompt
    std::string unescapePrompt(std::string const& text) const;

    // Whether the prompt and encoder states have been prefilled for the segment
    bool isPrefilled(SegmentId segment) const;

    // Result of the prefill: scores of the first output token, the states of the prefix positions (one per position if
    // the state manager requires all parent states, else only the last) and the number of prefix positions
    struct PrefillResult {
        std::shared_ptr<std::vector<Score>> scores;
        std::vector<HistoryState>           states;
        size_t                              length = 0ul;
    };

    Core::Status                  setupInitialStates(SegmentId segment);
    Core::Expected<PrefillResult> prefillWithInitializerModel(SegmentId segment, std::vector<s32> const& initialPrompt, std::vector<s32> const& suffixPrompt);
    // Prefill with the (combined) step model: initial prompt + encoder states with an empty cache, then the suffix prompt
    Core::Expected<PrefillResult> prefillWithStepModel(SegmentId segment, std::vector<s32> const& initialPrompt, std::vector<s32> const& suffixPrompt);
    // One call of the step model for one segment: the new positions `tokens` + `embeds` (may be nullptr) against the
    // given prefix states of `prefixLength` positions (0: empty cache)
    Core::Expected<PrefillResult> runStepModelChunk(std::vector<s32> const& tokens, Onnx::Value const* embeds, std::vector<HistoryState const*> const& prefixStates, size_t prefixLength, size_t steeringSlot);
    // Forward a batch of scoringContexts through the step ONNX model and put the resulting states and scores into the caches
    // and into `resolvedEntries`
    Core::Status cacheStatesAndScores(std::vector<PrefixSpeechLmScoringContextRef> const& scoringContextBatch, ResolvedEntryMap& resolvedEntries);

    void setupEncoderStatesValue(SegmentId segment);
    void setupEncoderStatesSizeValue(SegmentId segment);

    // Steering inputs of a step model run with the given slot per batch entry (nothing if the model has none)
    void addSteeringInputs(std::vector<s32> const& slots, std::vector<std::pair<std::string, Onnx::Value>>& inputs);
    // Return the steering slot of the segment data to the free slots
    void releaseSteeringSlot(SegmentData& data);
    // Only slot 0 (zeros), no slot in use
    void resetSteeringSlots();

    void logScoringBreakdown() const override;

    std::vector<s32> initialPromptLabels_;
    std::vector<s32> suffixPromptLabels_;
    bool             blankUpdatesHistory_;
    bool             silenceUpdatesHistory_;
    bool             loopUpdatesHistory_;
    size_t           maxBatchSize_;
    size_t           maxCachedScores_;
    bool             prefillWithStepModel_;
    int64_t          stepEmbedsDim_;  // feature dim of the "embeds" input of the step model, if it has one
    size_t           inputFeatureOffset_;
    size_t           inputFeatureSize_;         // 0: all features from the offset on
    Score            plausibilityScoreMargin_;  // -log(plausibility-threshold), infinite if off
    std::string      promptGroup_;

    std::shared_ptr<Onnx::Model> initializerOnnxModel_;
    std::shared_ptr<Onnx::Model> stepOnnxModel_;

    std::unique_ptr<StateManager>        stateManager_;
    std::vector<Onnx::OnnxStateVariable> stateVariables_;
    CompressedVectorFactoryPtr<float>    stateVectorFactory_;

    std::string initializerInitialPromptName_;
    std::string initializerInitialPromptLengthName_;
    std::string initializerEncoderStatesName_;
    std::string initializerEncoderStatesSizeName_;
    std::string initializerSuffixPromptName_;
    std::string initializerSuffixPromptLengthName_;
    std::string initializerScoresName_;

    std::string stepTokenName_;
    std::string stepTokenLengthName_;
    std::string stepEmbedsName_;
    std::string stepEmbedsLengthName_;
    std::string stepPrefixLengthName_;
    std::string stepScoresName_;
    std::string stepTopkScoresName_;
    std::string stepTopkIndicesName_;
    std::string stepSteeringTableName_;
    std::string stepSteeringIndexName_;

    // Activation steering: table (slots, K, F) in host memory (slot 0 zero), its device copy, free slots
    bool                  steerSearchSteps_ = false;  // `steering-scope` "all"
    size_t                numSteeringLayers_ = 0ul;
    size_t                steeringDim_       = 0ul;
    size_t                numSteeringSlots_  = 0ul;
    std::vector<f32>      steeringTable_;
    std::vector<size_t>   freeSteeringSlots_;
    Onnx::PersistentInput steeringTableInput_;
    bool                  steeringTableChanged_ = false;

    // Includes both the initializer and the step session runs
    Core::StopWatch onnxSessionTime_;
    // Merging the prefix states into the batched session inputs and splitting the outputs back up
    Core::StopWatch stateMarshallingTime_;
    Core::StopWatch contextPreparationTime_;

    std::unordered_map<SegmentId, SegmentData> segmentData_;
};

}  // namespace Nn

#endif  // PREFIX_SPEECH_LM_ONNX_LABEL_SCORER_HH
