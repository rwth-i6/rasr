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

#include "StateManagedOnnxLabelScorer.hh"

#include <Core/XmlStream.hh>

#include <Nn/Module.hh>

#include "ScoreAccessor.hh"

/*
 * Scoring context for ONNX models with state managed by a StateManager.
 * The state stores only the slice produced for the most recent token.
 */
namespace Nn {

StateManagedOnnxScoringContext::StateManagedOnnxScoringContext(HistoryState&& initialState)
        : labelSeq(),
          parent(),
          state(std::make_shared<HistoryState>(std::move(initialState))),
          scores() {
}

StateManagedOnnxScoringContext::StateManagedOnnxScoringContext(std::vector<LabelIndex>&&                       labelSeq,
                                                               Core::Ref<StateManagedOnnxScoringContext const> parent)
        : labelSeq(std::move(labelSeq)),
          parent(parent),
          state(),
          scores() {
}

bool StateManagedOnnxScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<StateManagedOnnxScoringContext const*>(other.get());

    if (otherPtr == nullptr) {
        return false;
    }

    return labelSeqEqual(labelSeq, otherPtr->labelSeq);
}

size_t StateManagedOnnxScoringContext::hash() const {
    return labelSeqHash(labelSeq);
}

static const std::vector<Onnx::IOSpecification> ioSpec = {
        Onnx::IOSpecification{
                "token",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1, 1}, {-1, -1}}},
        Onnx::IOSpecification{
                "token-length",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}}},
        Onnx::IOSpecification{
                "prefix-length",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}}},
        Onnx::IOSpecification{
                "encoder-states",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{1, -1, -2}, {-1, -1, -2}}},
        Onnx::IOSpecification{
                "encoder-states-size",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{1}, {-1}}},
        Onnx::IOSpecification{
                "scores",
                Onnx::IODirection::OUTPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, 1, -2}, {-1, -1, -2}}}};

/*
 * ==================================
 * == StateManagedOnnxLabelScorer ===
 * ==================================
 */

const Core::ParameterIntVector StateManagedOnnxLabelScorer::paramStartLabels(
        "start-labels",
        "Initial context consists of these tokens.",
        "",
        0,
        Core::Type<s32>::max,
        1);

const Core::ParameterBool StateManagedOnnxLabelScorer::paramBlankUpdatesHistory(
        "blank-updates-history",
        "Whether previously emitted blank labels should be used to update the recurrent state.",
        false);

const Core::ParameterBool StateManagedOnnxLabelScorer::paramSilenceUpdatesHistory(
        "silence-updates-history",
        "Whether previously emitted silence labels should be used to update the recurrent state.",
        false);

const Core::ParameterBool StateManagedOnnxLabelScorer::paramLoopUpdatesHistory(
        "loop-updates-history",
        "Whether loop transitions should update the recurrent state.",
        false);

const Core::ParameterInt StateManagedOnnxLabelScorer::paramMaxBatchSize(
        "max-batch-size",
        "Max number of scoring contexts that can be fed into the ONNX model at once.",
        Core::Type<int>::max);

const Core::ParameterInt StateManagedOnnxLabelScorer::paramMaxCachedScores(
        "max-cached-score-vectors",
        "Maximum size of cache that maps scoring contexts to scores and state slices. This prevents memory overflow in case of very long audio segments.",
        10000);

StateManagedOnnxLabelScorer::StateManagedOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::LM),
          blankUpdatesHistory_(paramBlankUpdatesHistory(config)),
          silenceUpdatesHistory_(paramSilenceUpdatesHistory(config)),
          loopUpdatesHistory_(paramLoopUpdatesHistory(config)),
          maxBatchSize_(paramMaxBatchSize(config)),
          stateManager_(Module::instance().createStateManager(
                  select("state-manager"),
                  Onnx::Session::executionProviderType(Core::Configuration(Core::Configuration(config, "onnx-model"), "session")))),
          stateVectorFactory_(Module::instance().createCompressedVectorFactory(select("state-compression"))),
          encoderStatesValue_(),
          encoderStatesSizeValue_(),
          scoreCache_(paramMaxCachedScores(config)),
          stateCache_(scoreCache_.maxSize()) {
    Core::Configuration modelConfig(config, "onnx-model");
    auto                key = modelConfig.getSelection();
    onnxModel_              = modelCache.getOrCreate<Onnx::Model>(key, modelConfig, ioSpec);
    tokenName_              = onnxModel_->mapping.getOnnxName("token");
    tokenLengthName_        = onnxModel_->mapping.getOnnxName("token-length");
    prefixLengthName_       = onnxModel_->mapping.getOnnxName("prefix-length");
    scoresName_             = onnxModel_->mapping.getOnnxName("scores");
    encoderStatesName_      = onnxModel_->mapping.getOnnxName("encoder-states");
    encoderStatesSizeName_  = onnxModel_->mapping.getOnnxName("encoder-states-size");

    stateManager_->setCudaStream(onnxModel_->session.cudaStream());
    stateVariables_ = onnxModel_->session.getStateVariablesMetadata();

    auto startLabels = paramStartLabels(config);
    startLabels_.insert(startLabels_.begin(), startLabels.begin(), startLabels.end());
}

Core::Status StateManagedOnnxLabelScorer::addInput(DataView const& input) {
    // Without encoder states the inputs are never read
    Core::Status status;
    if (usesEncoderStates()) {
        status = Precursor::addInput(input);
    }
    encoderStatesValue_     = Onnx::Value();
    encoderStatesSizeValue_ = Onnx::Value();
    return status;
}

bool StateManagedOnnxLabelScorer::usesEncoderStates() const {
    return encoderStatesName_ != "" or encoderStatesSizeName_ != "";
}

Core::Status StateManagedOnnxLabelScorer::getInitialScoringContext(ScoringContextRef& initialScoringContext) {
    auto rootState = stateManager_->initialState(stateVariables_, *stateVectorFactory_);
    if (rootState.empty()) {
        error("Initial recurrent state is empty.");
    }

    auto context = Core::ref(new StateManagedOnnxScoringContext(std::move(rootState)));

    for (auto const label : startLabels_) {
        std::vector<LabelIndex> labelSeq(context->labelSeq);
        labelSeq.push_back(label);
        context = Core::ref(new StateManagedOnnxScoringContext(std::move(labelSeq), context));
        ResolvedScoreMap resolvedScores;
        auto             status = cacheStatesAndScores({context}, resolvedScores);
        if (not status.ok()) {
            return status;
        }
    }
    initialScoringContext = context;
    return Core::Status();
}

Core::Status StateManagedOnnxLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType, ScoringContextRef& extendedContext) {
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
    if (not updateState) {
        extendedContext = scoringContext;
        return Core::Status();
    }

    StateManagedOnnxScoringContextRef context(dynamic_cast<StateManagedOnnxScoringContext const*>(scoringContext.get()));
    verify(context);

    std::vector<LabelIndex> labelSeq(context->labelSeq);
    labelSeq.push_back(nextToken);
    extendedContext = Core::ref(new StateManagedOnnxScoringContext(std::move(labelSeq), context));
    return Core::Status();
}

void StateManagedOnnxLabelScorer::resetInternal() {
    Precursor::resetInternal();
    onnxSessionTime_.reset();
    stateMarshallingTime_.reset();
    contextPreparationTime_.reset();
    encoderStatesValue_     = Onnx::Value();
    encoderStatesSizeValue_ = Onnx::Value();
    scoreCache_.clear();
    stateCache_.clear();
}

Core::Status StateManagedOnnxLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext, std::optional<ScoreAccessorRef>& scoreAccessor) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors;
    auto                                         status = computeScoreAccessors({scoringContext}, scoreAccessors);
    scoreAccessor                                       = scoreAccessors.front();
    return status;
}

Core::Status StateManagedOnnxLabelScorer::computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts, std::vector<std::optional<ScoreAccessorRef>>& scoreAccessors) {
    scoreAccessors.assign(scoringContexts.size(), std::nullopt);
    if (scoringContexts.empty()) {
        return Core::Status();
    }

    if (usesEncoderStates() and (expectMoreFeatures_ or bufferSize() == 0)) {
        countUncomputedAccessors(scoringContexts.size());
        return Core::Status();
    }

    /*
     * Identify unique scoring contexts that still need session runs
     */
    contextPreparationTime_.start();
    ResolvedScoreMap                                                                            resolvedScores;
    std::unordered_set<StateManagedOnnxScoringContextRef, ScoringContextHash, ScoringContextEq> uniqueUncachedScoringContexts;
    for (auto const& scoringContext : scoringContexts) {
        StateManagedOnnxScoringContextRef context(dynamic_cast<StateManagedOnnxScoringContext const*>(scoringContext.get()));
        verify(context);
        if (context->scores) {
            // Kept on the context because its parent is cut, so it can't be forwarded again
            continue;
        }
        // Take cached scores out now, as later insertions could evict them
        auto cachedScores = scoreCache_.get(context);
        if (not context->state) {
            auto cachedState = stateCache_.get(context);
            if (cachedState and cachedScores) {
                context->state = cachedState->get();
                resolvedScores.emplace(context, cachedScores->get());
                continue;
            }
        }
        else if (cachedScores) {
            resolvedScores.emplace(context, cachedScores->get());
            continue;
        }
        // New contexts, and contexts that kept their parent but whose scores were evicted
        uniqueUncachedScoringContexts.emplace(context);
    }
    contextPreparationTime_.stop();

    countUncomputedAccessors(scoringContexts.size() - uniqueUncachedScoringContexts.size());

    /*
     * Fill state and score caches for all uncached scoring contexts
     */
    std::vector<StateManagedOnnxScoringContextRef> scoringContextBatch;
    scoringContextBatch.reserve(std::min(uniqueUncachedScoringContexts.size(), maxBatchSize_));
    for (auto const& scoringContext : uniqueUncachedScoringContexts) {
        scoringContextBatch.push_back(scoringContext);
        if (scoringContextBatch.size() == maxBatchSize_) {
            auto status = cacheStatesAndScores(scoringContextBatch, resolvedScores);
            if (not status.ok()) {
                return status;
            }
            scoringContextBatch.clear();
        }
    }
    auto status = cacheStatesAndScores(scoringContextBatch, resolvedScores);
    if (not status.ok()) {
        return status;
    }

    /*
     * Assign resolved scores to result vector
     */
    contextPreparationTime_.start();
    for (size_t i = 0ul; i < scoringContexts.size(); ++i) {
        StateManagedOnnxScoringContextRef context(dynamic_cast<StateManagedOnnxScoringContext const*>(scoringContexts[i].get()));
        if (not context->state) {
            // Equal to a context that was forwarded in this call in its place; its children need the state
            auto forwardedContext = uniqueUncachedScoringContexts.find(context);
            if (forwardedContext != uniqueUncachedScoringContexts.end()) {
                context->state = (*forwardedContext)->state;
            }
        }
        auto scores = context->scores;
        if (not scores) {
            auto resolved = resolvedScores.find(context);
            if (resolved == resolvedScores.end()) {
                return Core::Status(Core::StatusCode::Internal, "No scores computed for scoring context");
            }
            scores = resolved->second;
        }
        scoreAccessors[i] = Core::ref(new VectorScoreAccessor(scores, context->labelSeq.empty() ? 0ul : context->labelSeq.size() - 1ul));
    }
    contextPreparationTime_.stop();

    return Core::Status();
}

size_t StateManagedOnnxLabelScorer::getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const {
    return 0ul;
}

void StateManagedOnnxLabelScorer::setupEncoderStatesValue() {
    if (not encoderStatesValue_.empty()) {
        return;
    }

    u32  T                    = bufferSize();
    auto inputFeatureDataView = getInput(0);
    verify(inputFeatureDataView);

    encoderStatesValue_ = Onnx::Value::createEmpty<f32>({1l, static_cast<int64_t>(T), static_cast<int64_t>(inputFeatureDataView->size())});
    for (size_t t = 0ul; t < T; ++t) {
        inputFeatureDataView = getInput(t);
        verify(inputFeatureDataView);
        std::copy(inputFeatureDataView->data(), inputFeatureDataView->data() + inputFeatureDataView->size(), encoderStatesValue_.data<f32>(0, t));
    }
}

void StateManagedOnnxLabelScorer::setupEncoderStatesSizeValue() {
    if (not encoderStatesSizeValue_.empty()) {
        return;
    }
    encoderStatesSizeValue_ = Onnx::Value::create(std::vector<s32>{static_cast<s32>(bufferSize())});
}

Core::Status StateManagedOnnxLabelScorer::cacheStatesAndScores(std::vector<StateManagedOnnxScoringContextRef> const& scoringContextBatch, ResolvedScoreMap& resolvedScores) {
    if (scoringContextBatch.empty()) {
        return Core::Status();
    }

    // Can't score before any encoder features are buffered; defer (mirrors the guard in computeScoreAccessors()).
    if (usesEncoderStates() and bufferSize() == 0ul) {
        return Core::Status();
    }

    std::vector<size_t>              prefixLengths;
    std::vector<HistoryState const*> prefixStates;
    prefixLengths.reserve(scoringContextBatch.size());
    prefixStates.reserve(scoringContextBatch.size());

    // Fill in prefix states
    for (auto const& context : scoringContextBatch) {
        auto parent = context->parent;

        if (stateManager_->requiresAllParentStates()) {
            size_t prefixLength = parent->labelSeq.size();
            prefixLengths.push_back(prefixLength);
            prefixStates.resize(prefixStates.size() + prefixLength);

            size_t offset = prefixStates.size() - prefixLength;
            for (size_t i = 0ul; i < prefixLength; ++i) {
                prefixStates[offset + prefixLength - i - 1] = parent->state.get();
                parent                                      = parent->parent;
            }
        }
        else {
            prefixLengths.push_back(parent->labelSeq.size());
            prefixStates.push_back(parent->state.get());
        }
    }

    std::vector<std::pair<std::string, Onnx::Value>> inputs;
    std::vector<std::string>                         targets;
    stateMarshallingTime_.start();
    stateManager_->mergeStates(stateVariables_, prefixLengths, prefixStates, inputs, targets);
    stateMarshallingTime_.stop();

    Math::FastMatrix<s32> tokens(scoringContextBatch.size(), 1);
    for (size_t i = 0ul; i < scoringContextBatch.size(); ++i) {
        tokens.at(i, 0) = static_cast<s32>(scoringContextBatch[i]->labelSeq.back());
    }
    inputs.emplace_back(tokenName_, Onnx::Value::create(tokens));
    inputs.emplace_back(tokenLengthName_, Onnx::Value::create(std::vector<s32>(scoringContextBatch.size(), 1)));  // All suffix lengths are 1

    if (prefixLengthName_ != "") {
        std::vector<s32> stateLengths(prefixLengths.begin(), prefixLengths.end());
        inputs.emplace_back(prefixLengthName_, Onnx::Value::create(stateLengths));
    }
    if (encoderStatesName_ != "") {
        setupEncoderStatesValue();
        inputs.emplace_back(encoderStatesName_, encoderStatesValue_);
    }
    if (encoderStatesSizeName_ != "") {
        setupEncoderStatesSizeValue();
        inputs.emplace_back(encoderStatesSizeName_, encoderStatesSizeValue_);
    }

    targets.emplace(targets.begin(), scoresName_);

    std::vector<Onnx::Value> outputs;
    onnxSessionTime_.start();
    auto status = onnxModel_->session.run(std::move(inputs), targets, outputs);
    onnxSessionTime_.stop();
    if (not status.ok()) {
        return status;
    }

    for (size_t b = 0ul; b < scoringContextBatch.size(); ++b) {
        auto scores = std::make_shared<std::vector<Score>>();
        outputs.front().get(b, 0, *scores);
        scoreCache_.put(scoringContextBatch[b], scores);
        if (not stateManager_->requiresAllParentStates()) {
            scoringContextBatch[b]->scores = scores;
        }
        resolvedScores.emplace(scoringContextBatch[b], std::move(scores));
    }

    std::vector<Onnx::Value> stateOutputs(std::make_move_iterator(outputs.begin() + 1), std::make_move_iterator(outputs.end()));
    std::vector<size_t>      suffixLengths(scoringContextBatch.size(), 1ul);
    stateMarshallingTime_.start();
    auto splitStates = stateManager_->splitStates(stateVariables_, suffixLengths, stateOutputs, *stateVectorFactory_);
    stateMarshallingTime_.stop();
    verify_eq(splitStates.size(), scoringContextBatch.size());
    for (size_t i = 0ul; i < scoringContextBatch.size(); ++i) {
        scoringContextBatch[i]->state = std::make_shared<HistoryState>(std::move(splitStates[i]));
        stateCache_.put(scoringContextBatch[i], scoringContextBatch[i]->state);
        if (not stateManager_->requiresAllParentStates()) {
            scoringContextBatch[i]->parent.reset();
        }
    }
    return Core::Status();
}

void StateManagedOnnxLabelScorer::logScoringBreakdown() const {
    statisticsChannel_ << Core::XmlFull("onnx-session-time", onnxSessionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("state-marshalling-time", stateMarshallingTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("context-preparation-time", contextPreparationTime_.elapsedMilliseconds());
}

}  // namespace Nn
