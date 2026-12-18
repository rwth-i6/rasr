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

#include "StatefulOnnxLabelScorer.hh"

#include <algorithm>
#include <cstddef>
#include <utility>

#include <Core/Assertions.hh>
#include <Core/ReferenceCounting.hh>
#include <Core/XmlStream.hh>
#include <Flow/Timestamp.hh>
#include <Math/FastMatrix.hh>
#include <Mm/Module.hh>
#include <Onnx/OnnxStateVariable.hh>
#include <Onnx/Value.hh>
#include <Speech/Types.hh>

#include "ScoreAccessor.hh"
#include "ScoringContext.hh"

namespace Nn {

OnnxHiddenStateScoringContext::OnnxHiddenStateScoringContext()
        : labelHistory(), hiddenState(), requiresFinalize(false) {}

OnnxHiddenStateScoringContext::OnnxHiddenStateScoringContext(BoundedLabelHistory labelHistory, Onnx::OnnxNamedValuesRef state, bool requiresFinalize)
        : labelHistory(std::move(labelHistory)), hiddenState(state), requiresFinalize(requiresFinalize) {}

bool OnnxHiddenStateScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<OnnxHiddenStateScoringContext const*>(other.get());
    if (otherPtr == nullptr) {
        return false;
    }

    return labelHistory == otherPtr->labelHistory;
}

size_t OnnxHiddenStateScoringContext::hash() const {
    return labelHistory.hash();
}

typedef Core::Ref<OnnxHiddenStateScoringContext const> OnnxHiddenStateScoringContextRef;

/*
 * =============================
 * == StatefulOnnxLabelScorer ==
 * =============================
 */

const Core::ParameterBool StatefulOnnxLabelScorer::paramBlankUpdatesHistory(
        "blank-updates-history",
        "Whether previously emitted blank labels should be used to update the history.",
        false);

const Core::ParameterBool StatefulOnnxLabelScorer::paramSilenceUpdatesHistory(
        "silence-updates-history",
        "Whether previously emitted silence labels should be used to update the history.",
        false);

const Core::ParameterBool StatefulOnnxLabelScorer::paramLoopUpdatesHistory(
        "loop-updates-history",
        "Whether in the case of loop transitions every repeated emission should be used to update the history.",
        false);

const Core::ParameterInt StatefulOnnxLabelScorer::paramMaxBatchSize(
        "max-batch-size",
        "Max number of hidden-states that can be fed into the scorer ONNX model at once.",
        Core::Type<int>::max);

const Core::ParameterInt StatefulOnnxLabelScorer::paramMaxCachedScores(
        "max-cached-score-vectors",
        "Maximum size of cache that maps scoring contexts to scores. This prevents memory overflow in case of very long audio segments.",
        10000);

const Core::ParameterInt StatefulOnnxLabelScorer::paramExactHistoryLength(
        "exact-history-length",
        "Number of most recent labels a scoring context stores exactly; older labels are only kept as a chained 64-bit hash. "
        "Two scoring contexts are treated as equal if their histories have the same length, the same recent labels and the same hash of the older labels. "
        "Bounds the memory of a scoring context independently of the segment length. "
        "Set it larger than the number of labels in any segment for an exact comparison of the whole history.",
        16,
        1);

// The hidden states and the scores output are not part of the IO specs; they are handled by `Onnx::OnnxInitUpdateScoreBundle`.
// The scorer takes nothing but hidden states, so it has no IO spec of its own.
static const std::vector<Onnx::IOSpecification> stateInitializerModelIoSpec = {
        Onnx::IOSpecification{
                "encoder-states",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{1, -1, -2}, {-1, -1, -2}}},  // [1, T, E] or [B, T, E]
        Onnx::IOSpecification{
                "encoder-states-size",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{1}, {-1}}}};  // [1] or [B]

static const std::vector<Onnx::IOSpecification> stateUpdaterModelIoSpec = {
        Onnx::IOSpecification{
                "encoder-states",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{1, -1, -2}, {-1, -1, -2}}},  // [1, T, E] or [B, T, E]
        Onnx::IOSpecification{
                "encoder-states-size",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{1}, {-1}}},  // [1] or [B]
        Onnx::IOSpecification{
                "token",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{1}, {-1}}}};  // [1] or [B]

StatefulOnnxLabelScorer::StatefulOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::LM),
          blankUpdatesHistory_(paramBlankUpdatesHistory(config)),
          silenceUpdatesHistory_(paramSilenceUpdatesHistory(config)),
          loopUpdatesHistory_(paramLoopUpdatesHistory(config)),
          maxBatchSize_(paramMaxBatchSize(config)),
          exactHistoryLength_(paramExactHistoryLength(config)),
          initUpdateScoreBundle_(config, modelCache, stateInitializerModelIoSpec, stateUpdaterModelIoSpec, {}),
          initialHiddenState_(),
          encoderStatesValue_(),
          encoderStatesSizeValue_(),
          scoreCache_(paramMaxCachedScores(config)),
          stateCache_(scoreCache_.maxSize()) {
    initializerEncoderStatesName_     = initUpdateScoreBundle_.stateInitializerOnnxName("encoder-states");
    initializerEncoderStatesSizeName_ = initUpdateScoreBundle_.stateInitializerOnnxName("encoder-states-size");
    updaterEncoderStatesName_         = initUpdateScoreBundle_.stateUpdaterOnnxName("encoder-states");
    updaterEncoderStatesSizeName_     = initUpdateScoreBundle_.stateUpdaterOnnxName("encoder-states-size");
    updaterTokenName_                 = initUpdateScoreBundle_.stateUpdaterOnnxName("token");
}

Core::Expected<ScoringContextRef> StatefulOnnxLabelScorer::getInitialScoringContext() {
    return Core::ref(new OnnxHiddenStateScoringContext());
}

Core::Expected<ScoringContextRef> StatefulOnnxLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    bool updateState = false;
    switch (transitionType) {
        case TransitionType::BLANK_LOOP:
            updateState = blankUpdatesHistory_ and loopUpdatesHistory_;
            break;
        case TransitionType::SILENCE_LOOP:
            updateState = silenceUpdatesHistory_ and loopUpdatesHistory_;
            break;
        case TransitionType::LABEL_TO_BLANK:
        case TransitionType::INITIAL_BLANK:
            updateState = blankUpdatesHistory_;
            break;
        case TransitionType::LABEL_TO_SILENCE:
        case TransitionType::INITIAL_SILENCE:
            updateState = silenceUpdatesHistory_;
            break;
        case TransitionType::LABEL_LOOP:
            updateState = loopUpdatesHistory_;
            break;
        case TransitionType::BLANK_TO_LABEL:
        case TransitionType::SILENCE_TO_LABEL:
        case TransitionType::LABEL_TO_LABEL:
        case TransitionType::INITIAL_LABEL:
        case TransitionType::SENTENCE_END:
            updateState = true;
            break;
        default:
            error() << "Unknown transition type " << transitionType;
    }

    // If scoring context is not going to be modified, return the original one
    if (not updateState) {
        return scoringContext;
    }

    OnnxHiddenStateScoringContextRef onnxHiddenStateScoringContext(dynamic_cast<OnnxHiddenStateScoringContext const*>(scoringContext.get()));
    BoundedLabelHistory              newLabelHistory(onnxHiddenStateScoringContext->labelHistory, nextToken, exactHistoryLength_);

    // Re-use previous hidden-state but mark that finalization (i.e. hidden-state update) is required
    auto newScoringContext = Core::ref(new OnnxHiddenStateScoringContext(std::move(newLabelHistory), onnxHiddenStateScoringContext->hiddenState, true));

    auto hiddenState = stateCache_.get(newScoringContext);
    if (hiddenState) {
        newScoringContext->hiddenState      = *hiddenState;
        newScoringContext->requiresFinalize = false;
    }

    return newScoringContext;
}

Core::Status StatefulOnnxLabelScorer::addInput(DataView const& input) {
    // Without encoder states the inputs are never read
    if (not usesEncoderStates()) {
        return Core::Status();
    }

    auto status = Precursor::addInput(input);

    initialHiddenState_ = Onnx::OnnxNamedValuesRef();

    if (not encoderStatesValue_.empty()) {  // Any previously computed hidden state values are outdated now so reset them
        encoderStatesValue_     = Onnx::Value();
        encoderStatesSizeValue_ = Onnx::Value();
    }
    return status;
}

bool StatefulOnnxLabelScorer::usesEncoderStates() const {
    return initializerEncoderStatesName_ != "" or initializerEncoderStatesSizeName_ != "" or updaterEncoderStatesName_ != "" or updaterEncoderStatesSizeName_ != "";
}

void StatefulOnnxLabelScorer::resetInternal() {
    Precursor::resetInternal();
    initUpdateScoreBundle_.resetTimers();
    stateMarshallingTime_.reset();
    contextPreparationTime_.reset();
    stateCache_.clear();
    scoreCache_.clear();
    initialHiddenState_ = Onnx::OnnxNamedValuesRef();
}

Core::Expected<std::optional<ScoreAccessorRef>> StatefulOnnxLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors = TRY(computeScoreAccessors({scoringContext}));
    return scoreAccessors.front();
}

Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> StatefulOnnxLabelScorer::computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors(scoringContexts.size(), std::nullopt);
    if (scoringContexts.empty()) {
        return scoreAccessors;
    }

    if (usesEncoderStates() and (expectMoreFeatures_ or bufferSize() == 0)) {
        // Only allow scoring once all encoder states have been passed
        countUncomputedAccessors(scoringContexts.size());
        return scoreAccessors;
    }

    /*
     * Identify unique scoring contexts that still need session runs
     */
    contextPreparationTime_.start();
    ResolvedStateMap                                                                           resolvedStates;
    ResolvedScoreMap                                                                           resolvedScores;
    std::unordered_set<OnnxHiddenStateScoringContextRef, ScoringContextHash, ScoringContextEq> uniqueUncachedScoringContexts;

    for (auto const& scoringContext : scoringContexts) {
        // We need to finalize all scoring contexts before using them for scoring again.

        OnnxHiddenStateScoringContextRef onnxHiddenStateScoringContext(dynamic_cast<OnnxHiddenStateScoringContext const*>(scoringContext.get()));

        // Take states of non-finalized contexts out of the state cache now, as later insertions could evict them
        bool stateMissing = false;
        if (onnxHiddenStateScoringContext->requiresFinalize and resolvedStates.find(onnxHiddenStateScoringContext) == resolvedStates.end()) {
            auto cachedHiddenState = stateCache_.get(onnxHiddenStateScoringContext);
            if (cachedHiddenState) {
                resolvedStates.emplace(onnxHiddenStateScoringContext, *cachedHiddenState);
            }
            else {
                stateMissing = true;
            }
        }

        // Take cached scores out now for the same reason
        if (not stateMissing and resolvedScores.find(onnxHiddenStateScoringContext) == resolvedScores.end()) {
            auto cachedScores = scoreCache_.get(onnxHiddenStateScoringContext);
            if (cachedScores) {
                resolvedScores.emplace(onnxHiddenStateScoringContext, *cachedScores);
            }
        }

        if (stateMissing or resolvedScores.find(onnxHiddenStateScoringContext) == resolvedScores.end()) {
            // Group by unique scoring context
            uniqueUncachedScoringContexts.emplace(onnxHiddenStateScoringContext);
        }
    }
    contextPreparationTime_.stop();

    countUncomputedAccessors(scoringContexts.size() - uniqueUncachedScoringContexts.size());

    /*
     * Fill state and score caches for all uncached scoring contexts
     */
    std::vector<OnnxHiddenStateScoringContextRef> scoringContextBatch;
    scoringContextBatch.reserve(std::min(uniqueUncachedScoringContexts.size(), maxBatchSize_));
    for (auto scoringContext : uniqueUncachedScoringContexts) {
        scoringContextBatch.push_back(scoringContext);
        if (scoringContextBatch.size() == maxBatchSize_) {  // Batch is full -> forward now
            TRY(cacheStates(scoringContextBatch, resolvedStates));
            TRY(cacheScores(scoringContextBatch, resolvedStates, resolvedScores));
            scoringContextBatch.clear();
        }
    }

    // Forward remaining scoring contexts
    TRY(cacheStates(scoringContextBatch, resolvedStates));
    TRY(cacheScores(scoringContextBatch, resolvedStates, resolvedScores));

    /*
     * Assign resolved states to scoring contexts and resolved scores to result vector
     */
    contextPreparationTime_.start();
    for (size_t contextIndex = 0ul; contextIndex < scoringContexts.size(); ++contextIndex) {
        OnnxHiddenStateScoringContextRef onnxHiddenStateScoringContext(dynamic_cast<OnnxHiddenStateScoringContext const*>(scoringContexts[contextIndex].get()));

        if (onnxHiddenStateScoringContext->requiresFinalize) {
            auto hiddenState = resolvedStates.find(onnxHiddenStateScoringContext);
            if (hiddenState == resolvedStates.end()) {
                contextPreparationTime_.stop();
                return std::unexpected(Core::Status(Core::StatusCode::Internal, "No hidden state computed for scoring context"));
            }
            onnxHiddenStateScoringContext->hiddenState      = hiddenState->second;
            onnxHiddenStateScoringContext->requiresFinalize = false;
        }

        auto scoreVec = resolvedScores.find(onnxHiddenStateScoringContext);
        if (scoreVec == resolvedScores.end()) {
            contextPreparationTime_.stop();
            return std::unexpected(Core::Status(Core::StatusCode::Internal, "No scores computed for scoring context"));
        }
        scoreAccessors[contextIndex] = Core::ref(new VectorScoreAccessor(scoreVec->second, 0ul));
    }
    contextPreparationTime_.stop();

    return scoreAccessors;
}

size_t StatefulOnnxLabelScorer::getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const {
    return 0u;
}

Core::Status StatefulOnnxLabelScorer::cacheScores(std::vector<OnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap const& resolvedStates, ResolvedScoreMap& resolvedScores) {
    if (scoringContextBatch.empty()) {
        return Core::Status();
    }

    // Fetched before the timed block below because it runs a session of its own
    Onnx::OnnxNamedValuesRef initialHiddenState;
    for (auto const& scoringContext : scoringContextBatch) {
        if (scoringContext->labelHistory.empty()) {
            initialHiddenState = TRY(computeInitialHiddenState());
            break;
        }
    }

    /*
     * Collect the hidden state of each scoring context in the batch
     */
    std::vector<Onnx::OnnxNamedValuesRef> hiddenStates;
    {
        Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);
        hiddenStates.reserve(scoringContextBatch.size());
        for (auto const& scoringContext : scoringContextBatch) {
            if (scoringContext->labelHistory.empty()) {
                hiddenStates.push_back(initialHiddenState);
            }
            else if (scoringContext->requiresFinalize) {
                hiddenStates.push_back(resolvedStates.at(scoringContext));
            }
            else {
                hiddenStates.push_back(scoringContext->hiddenState);
            }
        }
    }

    /*
     * Run scorer and put resulting scores into cache map and resolved scores
     */
    std::vector<std::shared_ptr<std::vector<Score>>> scoreVecs = TRY(initUpdateScoreBundle_.scores(hiddenStates));
    verify(scoreVecs.size() == scoringContextBatch.size());

    Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);
    for (size_t b = 0ul; b < scoringContextBatch.size(); ++b) {
        scoreCache_.put(scoringContextBatch[b], scoreVecs[b]);
        resolvedScores.emplace(scoringContextBatch[b], scoreVecs[b]);
    }
    return Core::Status();
}

Core::Expected<std::vector<Onnx::OnnxNamedValuesRef>> StatefulOnnxLabelScorer::updatedHiddenStates(std::vector<Onnx::OnnxNamedValuesRef> const& hiddenStatesBatch, std::vector<s32> nextTokensBatch) {
    Onnx::OnnxInitUpdateScoreBundle::SessionInputs sessionInputs;
    {
        Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);

        if (updaterEncoderStatesName_ != "") {
            setupEncoderStatesValue();
            sessionInputs.emplace_back(updaterEncoderStatesName_, encoderStatesValue_);
        }
        if (updaterEncoderStatesSizeName_ != "") {
            setupEncoderStatesSizeValue();
            sessionInputs.emplace_back(updaterEncoderStatesSizeName_, encoderStatesSizeValue_);
        }
        if (updaterTokenName_ != "") {
            sessionInputs.emplace_back(updaterTokenName_, Onnx::Value::create(nextTokensBatch));
        }
    }

    return initUpdateScoreBundle_.updatedStates(hiddenStatesBatch, std::move(sessionInputs));
}

Core::Status StatefulOnnxLabelScorer::cacheStates(std::vector<OnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap& resolvedStates) {
    std::vector<OnnxHiddenStateScoringContextRef> nonFinalizedContexts;
    std::vector<Onnx::OnnxNamedValuesRef>         hiddenStates;
    std::vector<s32>                              nextTokens;
    for (auto const& scoringContext : scoringContextBatch) {
        if (not scoringContext->requiresFinalize or resolvedStates.find(scoringContext) != resolvedStates.end()) {
            continue;
        }
        nonFinalizedContexts.push_back(scoringContext);
        if (scoringContext->hiddenState) {
            hiddenStates.push_back(scoringContext->hiddenState);
        }
        else {
            hiddenStates.push_back(TRY(computeInitialHiddenState()));
        }
        verify(not scoringContext->labelHistory.empty());
        nextTokens.push_back(scoringContext->labelHistory.back());
    }

    // If no scoring contexts need finalization, nothing has to be done
    if (nonFinalizedContexts.empty()) {
        return Core::Status();
    }

    std::vector<Onnx::OnnxNamedValuesRef> newHiddenStates = TRY(updatedHiddenStates(hiddenStates, nextTokens));
    verify(newHiddenStates.size() == nonFinalizedContexts.size());

    for (size_t i = 0ul; i < nonFinalizedContexts.size(); ++i) {
        stateCache_.put(nonFinalizedContexts[i], newHiddenStates[i]);
        resolvedStates.emplace(nonFinalizedContexts[i], newHiddenStates[i]);
    }
    return Core::Status();
}

Core::Expected<Onnx::OnnxNamedValuesRef> StatefulOnnxLabelScorer::computeInitialHiddenState() {
    verify(not expectMoreFeatures_ or (initializerEncoderStatesName_ == "" and initializerEncoderStatesSizeName_ == ""));

    if (not initialHiddenState_) {  // initialHiddenState_ is still sentinel value -> compute it
        Onnx::OnnxInitUpdateScoreBundle::SessionInputs sessionInputs;
        {
            Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);

            if (initializerEncoderStatesName_ != "") {
                setupEncoderStatesValue();
                sessionInputs.emplace_back(initializerEncoderStatesName_, encoderStatesValue_);
            }
            if (initializerEncoderStatesSizeName_ != "") {
                setupEncoderStatesSizeValue();
                sessionInputs.emplace_back(initializerEncoderStatesSizeName_, encoderStatesSizeValue_);
            }
        }

        initialHiddenState_ = TRY(initUpdateScoreBundle_.initialState(std::move(sessionInputs)));
    }

    return initialHiddenState_;
}

void StatefulOnnxLabelScorer::setupEncoderStatesValue() {
    if (not encoderStatesValue_.empty()) {
        return;
    }

    u32  T                    = bufferSize();
    auto inputFeatureDataView = getInput(0);

    encoderStatesValue_ = Onnx::Value::createEmpty<f32>({1l, static_cast<int64_t>(T), static_cast<int64_t>(inputFeatureDataView->size())});

    for (size_t t = 0ul; t < T; ++t) {
        inputFeatureDataView = getInput(t);
        std::copy(inputFeatureDataView->data(), inputFeatureDataView->data() + inputFeatureDataView->size(), encoderStatesValue_.data<f32>(0, t));
    }
}

void StatefulOnnxLabelScorer::setupEncoderStatesSizeValue() {
    if (not encoderStatesSizeValue_.empty()) {
        return;
    }

    u32 T = bufferSize();

    encoderStatesSizeValue_ = Onnx::Value::create(std::vector<s32>{static_cast<s32>(T)});
}

void StatefulOnnxLabelScorer::logScoringBreakdown() const {
    auto stateUpdateSessionTime = initUpdateScoreBundle_.initializerSessionTime().elapsedMilliseconds() + initUpdateScoreBundle_.updaterSessionTime().elapsedMilliseconds();
    auto stateMarshallingTime   = stateMarshallingTime_.elapsedMilliseconds() + initUpdateScoreBundle_.marshallingTime().elapsedMilliseconds();

    statisticsChannel_ << Core::XmlFull("state-update-session-time", stateUpdateSessionTime);
    statisticsChannel_ << Core::XmlFull("scorer-session-time", initUpdateScoreBundle_.scorerSessionTime().elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("state-marshalling-time", stateMarshallingTime);
    statisticsChannel_ << Core::XmlFull("context-preparation-time", contextPreparationTime_.elapsedMilliseconds());
}

}  // namespace Nn
