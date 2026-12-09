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

#include "PrefixSpeechLmOnnxLabelScorer.hh"

#include <Core/XmlStream.hh>

#include <Nn/Module.hh>
#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "ScoreAccessor.hh"

namespace Nn {

/*
 * ====================================
 * === PrefixSpeechLmScoringContext ===
 * ====================================
 */
PrefixSpeechLmScoringContext::PrefixSpeechLmScoringContext()
        : labelSeq(),
          historyLength(0ul),
          parent(),
          state() {
}

PrefixSpeechLmScoringContext::PrefixSpeechLmScoringContext(std::vector<LabelIndex>&&                     labelSeq,
                                                           size_t                                        historyLength,
                                                           Core::Ref<PrefixSpeechLmScoringContext const> parent,
                                                           std::shared_ptr<HistoryState>                 state)
        : labelSeq(std::move(labelSeq)),
          historyLength(historyLength),
          parent(parent),
          state(std::move(state)) {
}

size_t PrefixSpeechLmScoringContext::hash() const {
    return labelSeqHash(labelSeq);
}

bool PrefixSpeechLmScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<const PrefixSpeechLmScoringContext*>(other.get());
    if (otherPtr == nullptr) {
        return false;
    }

    return labelSeqEqual(labelSeq, otherPtr->labelSeq);
}

namespace {

/*
 * Score accessor for the top-k scores of the step model: provides them as sparse scores; `getScore` returns the score
 * of a listed label and the maximal score (impossible) for all other labels
 */
class SparseVectorScoreAccessor : public ScoreAccessor {
public:
    SparseVectorScoreAccessor(std::shared_ptr<PrefixSpeechLmSparseScores const> scores, TimeframeIndex time)
            : scores_(std::move(scores)),
              time_(time) {}

    Score getScore(TransitionType transitionType, LabelIndex labelIndex) const override {
        auto it = std::lower_bound(scores_->labels.begin(), scores_->labels.end(), labelIndex);
        if (it == scores_->labels.end() or *it != labelIndex) {
            return Core::Type<Score>::max;
        }
        return scores_->scores[it - scores_->labels.begin()];
    }

    std::optional<SparseScoreSpan> getSparseScores() const override {
        return SparseScoreSpan{.labels = scores_->labels, .scores = scores_->scores};
    }

    TimeframeIndex getTime() const override {
        return time_;
    }

private:
    std::shared_ptr<PrefixSpeechLmSparseScores const> scores_;
    TimeframeIndex                                    time_;
};

/*
 * Score accessor for the full distribution with a plausibility threshold: provides only the plausible labels as sparse
 * scores (so that the search only extends these), `getScore` returns the real score of any label (e.g. the sentence end,
 * which the search scores via `getScore`)
 */
class PlausibleScoreAccessor : public ScoreAccessor {
public:
    PlausibleScoreAccessor(std::shared_ptr<std::vector<Score>> dense, std::shared_ptr<PrefixSpeechLmSparseScores const> plausible, TimeframeIndex time)
            : dense_(std::move(dense)),
              plausible_(std::move(plausible)),
              time_(time) {}

    Score getScore(TransitionType transitionType, LabelIndex labelIndex) const override {
        verify(labelIndex < dense_->size());
        return (*dense_)[labelIndex];
    }

    std::optional<SparseScoreSpan> getSparseScores() const override {
        return SparseScoreSpan{.labels = plausible_->labels, .scores = plausible_->scores};
    }

    TimeframeIndex getTime() const override {
        return time_;
    }

private:
    std::shared_ptr<std::vector<Score>>               dense_;
    std::shared_ptr<PrefixSpeechLmSparseScores const> plausible_;
    TimeframeIndex                                    time_;
};

}  // namespace

/*
 * =====================================
 * === PrefixSpeechLmOnnxLabelScorer ===
 * =====================================
 */

static const std::vector<Onnx::IOSpecification> initializerIoSpec = {
        Onnx::IOSpecification{
                "initial-prompt",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1, -1}, {1, -1}}},
        Onnx::IOSpecification{
                "initial-prompt-length",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}, {1}}},
        Onnx::IOSpecification{
                "encoder-states",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -1, -2}, {1, -1, -2}}},
        Onnx::IOSpecification{
                "encoder-states-size",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}, {1}}},
        Onnx::IOSpecification{
                "suffix-prompt",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1, -1}, {1, -1}}},
        Onnx::IOSpecification{
                "suffix-prompt-length",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}, {1}}},
        Onnx::IOSpecification{
                "scores",
                Onnx::IODirection::OUTPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -2}, {1, -2}}}};

static const std::vector<Onnx::IOSpecification> stepIoSpec = {
        Onnx::IOSpecification{
                "token",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1, -1}, {-1, 1}}},
        Onnx::IOSpecification{
                "token-length",
                Onnx::IODirection::INPUT,
                true,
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
        // Combined prefill/step model (prefill-with-step-model): new positions given as vectors, e.g. the encoder states
        Onnx::IOSpecification{
                "embeds",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -1, -2}}},
        Onnx::IOSpecification{
                "embeds-length",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}}},
        Onnx::IOSpecification{
                "scores",
                Onnx::IODirection::OUTPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -1, -2}, {-1, 1, -2}}},
        // Optional top-k outputs of the step model: if both are mapped, a step only reads the scores of these labels
        // (provided as sparse scores) instead of the full `scores`; labels < 0 are ignored
        Onnx::IOSpecification{
                "topk-scores",
                Onnx::IODirection::OUTPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -1, -2}, {-1, 1, -2}}},
        Onnx::IOSpecification{
                "topk-indices",
                Onnx::IODirection::OUTPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT64},
                {{-1, -1, -2}, {-1, 1, -2}}},
        // Optional activation steering inputs: vectors (slots, K, F) added to the outputs of K layers, and the slot
        // of each batch entry (slot 0: zeros, no steering)
        Onnx::IOSpecification{
                "steering-table",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -2, -2}}},
        Onnx::IOSpecification{
                "steering-index",
                Onnx::IODirection::INPUT,
                true,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{-1}}}};

const Core::ParameterIntVector PrefixSpeechLmOnnxLabelScorer::paramInitialPromptLabels(
        "initial-prompt-labels",
        "Token ids for the prompt fed into the LM before the input features.",
        "",
        0,
        Core::Type<s32>::max,
        0);

const Core::ParameterIntVector PrefixSpeechLmOnnxLabelScorer::paramSuffixPromptLabels(
        "suffix-prompt-labels",
        "Token ids for the prompt fed into the LM after the input features.",
        "",
        0,
        Core::Type<s32>::max,
        0);

const Core::ParameterBool PrefixSpeechLmOnnxLabelScorer::paramBlankUpdatesHistory(
        "blank-updates-history",
        "Whether previously emitted blank labels should be used to update the recurrent state.",
        false);

const Core::ParameterBool PrefixSpeechLmOnnxLabelScorer::paramSilenceUpdatesHistory(
        "silence-updates-history",
        "Whether previously emitted silence labels should be used to update the recurrent state.",
        false);

const Core::ParameterBool PrefixSpeechLmOnnxLabelScorer::paramLoopUpdatesHistory(
        "loop-updates-history",
        "Whether loop transitions should update the recurrent state.",
        false);

const Core::ParameterBool PrefixSpeechLmOnnxLabelScorer::paramPrefillWithStepModel(
        "prefill-with-step-model",
        "Run the prefill with the step model instead of a separate initializer model, so that the LM weights are loaded only once. "
        "The step model then takes several new positions at once (combined prefill/step model): tokens (\"token\") and/or "
        "vectors (\"embeds\", e.g. the encoder states). The prefill runs it twice: initial prompt + encoder states with an "
        "empty cache, then the suffix prompt.",
        false);

const Core::ParameterInt PrefixSpeechLmOnnxLabelScorer::paramMaxBatchSize(
        "max-batch-size",
        "Max number of scoring contexts that can be fed into the step ONNX model at once.",
        Core::Type<int>::max);

const Core::ParameterInt PrefixSpeechLmOnnxLabelScorer::paramMaxCachedScores(
        "max-cached-score-vectors",
        "Maximum size of cache that maps scoring contexts to scores and state slices. In multi-segment usage this applies to each segment separately.",
        10000);

const Core::ParameterString PrefixSpeechLmOnnxLabelScorer::paramModelCacheKey(
        "model-cache-key",
        "Key under which the ONNX models are shared with other label scorers of the same search (e.g. two label scorers on "
        "the same model with different inputs): label scorers with the same key use the same loaded models, so the "
        "model configs must be the same. Default: the config path of the models, i.e. no sharing.",
        "");

const Core::ParameterInt PrefixSpeechLmOnnxLabelScorer::paramInputFeatureOffset(
        "input-feature-offset",
        "Use only the input features from this index on (per time step), e.g. if the features of several label scorers "
        "are concatenated.",
        0,
        0);

const Core::ParameterInt PrefixSpeechLmOnnxLabelScorer::paramInputFeatureSize(
        "input-feature-size",
        "Use only this many input features from input-feature-offset on (per time step); 0: all.",
        0,
        0);

const Core::ParameterFloat PrefixSpeechLmOnnxLabelScorer::paramPlausibilityThreshold(
        "plausibility-threshold",
        "If > 0 (alpha): only labels with probability >= alpha * the probability of the best label can be extended "
        "(adaptive plausibility constraint of contrastive decoding), provided as sparse scores. The scores of all labels "
        "stay available, e.g. for the sentence end. Only applies to the full score distributions (not to top-k outputs).",
        0.0,
        0.0,
        1.0);

const Core::ParameterString PrefixSpeechLmOnnxLabelScorer::paramPromptGroup(
        "prompt-group",
        "Prompt group of this label scorer for the prompts passed per segment (e.g. from Python): label scorers of a named "
        "group get the prompts given for this group, if any, instead of the default prompts (e.g. a second label scorer "
        "that scores with a different instruction). Empty: the default group.",
        "");

const Core::ParameterString PrefixSpeechLmOnnxLabelScorer::paramSteeringScope(
        "steering-scope",
        "Activation steering (step model inputs steering-table/steering-index, vectors set per segment): \"prefill\" "
        "steers only the prefill (prompt and encoder states; the search steps see the steered states via the cache), "
        "\"all\" also every search step.",
        "prefill");

PrefixSpeechLmOnnxLabelScorer::PrefixSpeechLmOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::LM),
          blankUpdatesHistory_(paramBlankUpdatesHistory(config)),
          silenceUpdatesHistory_(paramSilenceUpdatesHistory(config)),
          loopUpdatesHistory_(paramLoopUpdatesHistory(config)),
          maxBatchSize_(paramMaxBatchSize(config)),
          maxCachedScores_(paramMaxCachedScores(config)),
          prefillWithStepModel_(paramPrefillWithStepModel(config)),
          stepEmbedsDim_(0l),
          inputFeatureOffset_(paramInputFeatureOffset(config)),
          inputFeatureSize_(paramInputFeatureSize(config)),
          plausibilityScoreMargin_(paramPlausibilityThreshold(config) > 0.0 ? -std::log(paramPlausibilityThreshold(config)) : Core::Type<Score>::max),
          promptGroup_(paramPromptGroup(config)),
          stateManager_(Module::instance().createStateManager(
                  select("state-manager"),
                  Onnx::Session::executionProviderType(Core::Configuration(Core::Configuration(config, "step-model"), "session")))),
          stateVectorFactory_(Module::instance().createCompressedVectorFactory(select("state-compression"))),
          segmentData_() {
    auto                modelCacheKey = paramModelCacheKey(config);
    Core::Configuration stepModelConfig(config, "step-model");
    stepOnnxModel_ = modelCache.getOrCreate<Onnx::Model>(modelCacheKey.empty() ? stepModelConfig.getSelection() : modelCacheKey + ".step-model", stepModelConfig, stepIoSpec);

    // All state inputs go to the step model, so the states are written on its stream
    stateManager_->setCudaStream(stepOnnxModel_->session.cudaStream());
    stateVariables_ = stepOnnxModel_->session.getStateVariablesMetadata();

    stepTokenName_        = stepOnnxModel_->mapping.getOnnxName("token");
    stepTokenLengthName_  = stepOnnxModel_->mapping.getOnnxName("token-length");
    stepEmbedsName_       = stepOnnxModel_->mapping.getOnnxName("embeds");
    stepEmbedsLengthName_ = stepOnnxModel_->mapping.getOnnxName("embeds-length");
    stepPrefixLengthName_ = stepOnnxModel_->mapping.getOnnxName("prefix-length");
    stepScoresName_       = stepOnnxModel_->mapping.getOnnxName("scores");
    stepTopkScoresName_   = stepOnnxModel_->mapping.getOnnxName("topk-scores");
    stepTopkIndicesName_  = stepOnnxModel_->mapping.getOnnxName("topk-indices");
    if ((stepTopkScoresName_ == "") != (stepTopkIndicesName_ == "")) {
        criticalError("Step model: either both or none of topk-scores and topk-indices must be mapped");
    }

    if (stepEmbedsName_ != "") {
        auto embedsShape = stepOnnxModel_->session.getInputShape(stepEmbedsName_);
        if (embedsShape.size() != 3ul or embedsShape[2] <= 0l) {
            criticalError("The \"embeds\" input of the step model must have the shape (batch, time, F) with a fixed F");
        }
        stepEmbedsDim_ = embedsShape[2];
    }

    stepSteeringTableName_ = stepOnnxModel_->mapping.getOnnxName("steering-table");
    stepSteeringIndexName_ = stepOnnxModel_->mapping.getOnnxName("steering-index");
    if ((stepSteeringTableName_ == "") != (stepSteeringIndexName_ == "")) {
        criticalError("Step model: either both or none of steering-table and steering-index must be mapped");
    }
    if (stepSteeringTableName_ != "") {
        auto tableShape = stepOnnxModel_->session.getInputShape(stepSteeringTableName_);
        if (tableShape.size() != 3ul or tableShape[1] <= 0l or tableShape[2] <= 0l) {
            criticalError("The \"steering-table\" input of the step model must have the shape (slots, K, F) with fixed K and F");
        }
        numSteeringLayers_ = static_cast<size_t>(tableShape[1]);
        steeringDim_       = static_cast<size_t>(tableShape[2]);
        resetSteeringSlots();
    }
    auto steeringScope = paramSteeringScope(config);
    if (steeringScope == "all") {
        steerSearchSteps_ = true;
    }
    else if (steeringScope != "prefill") {
        criticalError() << "Unknown steering-scope \"" << steeringScope << "\"; must be \"prefill\" or \"all\"";
    }
    if (prefillWithStepModel_) {
        // No initializer model: the step model takes the encoder states itself
        if (stepEmbedsName_ == "") {
            criticalError("prefill-with-step-model requires a step model with the input \"embeds\"");
        }
    }
    else {
        Core::Configuration initializerModelConfig(config, "initializer-model");
        initializerOnnxModel_ = modelCache.getOrCreate<Onnx::Model>(
                modelCacheKey.empty() ? initializerModelConfig.getSelection() : modelCacheKey + ".initializer-model", initializerModelConfig, initializerIoSpec);

        initializerInitialPromptName_       = initializerOnnxModel_->mapping.getOnnxName("initial-prompt");
        initializerInitialPromptLengthName_ = initializerOnnxModel_->mapping.getOnnxName("initial-prompt-length");
        initializerEncoderStatesName_       = initializerOnnxModel_->mapping.getOnnxName("encoder-states");
        initializerEncoderStatesSizeName_   = initializerOnnxModel_->mapping.getOnnxName("encoder-states-size");
        initializerSuffixPromptName_        = initializerOnnxModel_->mapping.getOnnxName("suffix-prompt");
        initializerSuffixPromptLengthName_  = initializerOnnxModel_->mapping.getOnnxName("suffix-prompt-length");
        initializerScoresName_              = initializerOnnxModel_->mapping.getOnnxName("scores");
    }

    auto initialPromptLabels = paramInitialPromptLabels(config);
    auto suffixPromptLabels  = paramSuffixPromptLabels(config);
    initialPromptLabels_.insert(initialPromptLabels_.begin(), initialPromptLabels.begin(), initialPromptLabels.end());
    suffixPromptLabels_.insert(suffixPromptLabels_.begin(), suffixPromptLabels.begin(), suffixPromptLabels.end());
}

PrefixSpeechLmOnnxLabelScorer::SegmentData::SegmentData(size_t maxCachedScores)
        : encoderStatesValue(),
          encoderStatesSizeValue(),
          initialContext(),
          scoreCache(maxCachedScores),
          stateCache(maxCachedScores) {}

PrefixSpeechLmOnnxLabelScorer::SegmentData& PrefixSpeechLmOnnxLabelScorer::segmentData(SegmentId segment) {
    return segmentData_.try_emplace(segment, maxCachedScores_).first->second;
}

void PrefixSpeechLmOnnxLabelScorer::resetInternal() {
    Precursor::resetInternal();
    segmentData_.clear();
    resetSteeringSlots();
}

void PrefixSpeechLmOnnxLabelScorer::resetStatisticsInternal() {
    Precursor::resetStatisticsInternal();
    onnxSessionTime_.reset();
    stateMarshallingTime_.reset();
    contextPreparationTime_.reset();
}

void PrefixSpeechLmOnnxLabelScorer::addSegment(SegmentId segment) {
    Precursor::addSegment(segment);
    // Create the segment data here, so that it is never inserted while contexts of other segments are processed
    auto old = segmentData_.find(segment);
    if (old != segmentData_.end()) {
        releaseSteeringSlot(old->second);
        segmentData_.erase(old);
    }
    segmentData(segment);
}

void PrefixSpeechLmOnnxLabelScorer::removeSegment(SegmentId segment) {
    Precursor::removeSegment(segment);
    auto data = segmentData_.find(segment);
    if (data != segmentData_.end()) {
        releaseSteeringSlot(data->second);
        segmentData_.erase(data);
    }
}

PrefixSpeechLmOnnxLabelScorer::CachedScores PrefixSpeechLmOnnxLabelScorer::withPlausibleLabels(std::shared_ptr<std::vector<Score>> dense) const {
    CachedScores cached{.dense = std::move(dense), .sparse = {}, .plausible = {}};
    if (plausibilityScoreMargin_ >= Core::Type<Score>::max or cached.dense->empty()) {
        return cached;
    }
    auto const& scores    = *cached.dense;
    Score       limit     = *std::min_element(scores.begin(), scores.end()) + plausibilityScoreMargin_;
    auto        plausible = std::make_shared<PrefixSpeechLmSparseScores>();
    for (size_t label = 0ul; label < scores.size(); ++label) {
        if (scores[label] <= limit) {
            plausible->labels.push_back(static_cast<LabelIndex>(label));
            plausible->scores.push_back(scores[label]);
        }
    }
    cached.plausible = std::move(plausible);
    return cached;
}

void PrefixSpeechLmOnnxLabelScorer::addSegmentInput(SegmentId segment, DataView const& input) {
    if (inputFeatureOffset_ > 0ul or inputFeatureSize_ > 0ul) {
        size_t size = inputFeatureSize_ > 0ul ? inputFeatureSize_ : input.size() - std::min(inputFeatureOffset_, input.size());
        if (inputFeatureOffset_ + size > input.size() or size == 0ul) {
            criticalError() << "Input features of size " << input.size() << " don't contain input-feature-offset " << inputFeatureOffset_ << " + input-feature-size " << inputFeatureSize_;
        }
        Precursor::addSegmentInput(segment, DataView(input, size, inputFeatureOffset_));
    }
    else {
        Precursor::addSegmentInput(segment, input);
    }
    auto& data                  = segmentData(segment);
    data.encoderStatesValue     = Onnx::Value();
    data.encoderStatesSizeValue = Onnx::Value();
    data.scoreCache.clear();
    data.stateCache.clear();
}

void PrefixSpeechLmOnnxLabelScorer::setInitialPrompt(std::vector<s32> const& prompt, SegmentId segment) {
    auto& data         = segmentData(segment);
    data.initialPrompt = prompt;
    // The prefill may have been computed with the previous prompt
    data.scoreCache.clear();
    data.stateCache.clear();
}

std::string const& PrefixSpeechLmOnnxLabelScorer::promptGroup() const {
    return promptGroup_;
}

void PrefixSpeechLmOnnxLabelScorer::setSuffixPrompt(std::vector<s32> const& prompt, SegmentId segment) {
    auto& data        = segmentData(segment);
    data.suffixPrompt = prompt;
    // The prefill may have been computed with the previous prompt
    data.scoreCache.clear();
    data.stateCache.clear();
}

bool PrefixSpeechLmOnnxLabelScorer::supportsSteering() const {
    return stepSteeringTableName_ != "";
}

size_t PrefixSpeechLmOnnxLabelScorer::numSteeringLayers() const {
    return numSteeringLayers_;
}

size_t PrefixSpeechLmOnnxLabelScorer::steeringDim() const {
    return steeringDim_;
}

void PrefixSpeechLmOnnxLabelScorer::setSteering(std::vector<f32> const& vectors, SegmentId segment) {
    if (not supportsSteering()) {
        error("Steering vectors were given but the step model has no steering-table/steering-index inputs");
        return;
    }
    if (not prefillWithStepModel_) {
        error("Steering is only supported with prefill-with-step-model (the initializer model has no steering inputs)");
        return;
    }
    size_t size = numSteeringLayers_ * steeringDim_;
    if (not vectors.empty() and vectors.size() != size) {
        error() << "Got " << vectors.size() << " steering values; the step model expects " << numSteeringLayers_ << " x " << steeringDim_;
        return;
    }

    auto& data = segmentData(segment);
    if (vectors.empty()) {
        releaseSteeringSlot(data);  // no steering
    }
    else {
        if (data.steeringSlot == 0ul) {
            if (freeSteeringSlots_.empty()) {
                data.steeringSlot = numSteeringSlots_++;
                steeringTable_.resize(numSteeringSlots_ * size, 0.0f);
            }
            else {
                data.steeringSlot = freeSteeringSlots_.back();
                freeSteeringSlots_.pop_back();
            }
        }
        std::copy(vectors.begin(), vectors.end(), steeringTable_.begin() + data.steeringSlot * size);
        steeringTableChanged_ = true;
    }
    // The prefill may have been computed with the previous steering
    data.scoreCache.clear();
    data.stateCache.clear();
}

void PrefixSpeechLmOnnxLabelScorer::releaseSteeringSlot(SegmentData& data) {
    if (data.steeringSlot == 0ul) {
        return;
    }
    // The table entry stays as it is until the slot is reused; no batch entry refers to it anymore
    freeSteeringSlots_.push_back(data.steeringSlot);
    data.steeringSlot = 0ul;
}

void PrefixSpeechLmOnnxLabelScorer::resetSteeringSlots() {
    numSteeringSlots_ = 1ul;  // slot 0: zeros
    steeringTable_.assign(numSteeringLayers_ * steeringDim_, 0.0f);
    freeSteeringSlots_.clear();
    steeringTableChanged_ = true;
}

void PrefixSpeechLmOnnxLabelScorer::addSteeringInputs(std::vector<s32> const& slots, std::vector<std::pair<std::string, Onnx::Value>>& inputs) {
    if (not supportsSteering()) {
        return;
    }
    if (steeringTableChanged_) {
        auto table = Onnx::Value::createEmpty<f32>({static_cast<int64_t>(numSteeringSlots_), static_cast<int64_t>(numSteeringLayers_), static_cast<int64_t>(steeringDim_)});
        std::copy(steeringTable_.begin(), steeringTable_.end(), table.data<f32>());
        steeringTableInput_.set(std::move(table));
        steeringTableChanged_ = false;
    }
    // Uploaded to the device on the first use after a change, then reused
    inputs.emplace_back(stepSteeringTableName_, steeringTableInput_.view(stepOnnxModel_->session));
    inputs.emplace_back(stepSteeringIndexName_, Onnx::Value::create(slots));
}

ScoringContextRef PrefixSpeechLmOnnxLabelScorer::getInitialSegmentScoringContext(SegmentId segment) {
    auto& data = segmentData(segment);
    if (not data.initialContext) {
        auto context        = Core::ref(new PrefixSpeechLmScoringContext());
        context->segment    = segment;
        data.initialContext = context;
    }
    return data.initialContext;
}

ScoringContextRef PrefixSpeechLmOnnxLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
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
        return scoringContext;
    }

    PrefixSpeechLmScoringContextRef context(dynamic_cast<PrefixSpeechLmScoringContext const*>(scoringContext.get()));
    verify(context);

    std::vector<LabelIndex> labelSeq(context->labelSeq);
    labelSeq.push_back(nextToken);
    auto newContext     = Core::ref(new PrefixSpeechLmScoringContext(std::move(labelSeq), context->historyLength + 1ul, context));
    newContext->segment = context->segment;
    return newContext;
}

std::vector<std::optional<ScoreAccessorRef>> PrefixSpeechLmOnnxLabelScorer::computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    if (scoringContexts.empty()) {
        return {};
    }

    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors(scoringContexts.size(), std::nullopt);

    // Only allow scoring once all encoder states of a segment have been passed
    auto segmentReady = [this](SegmentId segment) {
        return not expectMoreFeatures(segment) and bufferSize(segment) != 0ul;
    };

    // Run the initializer of all ready segments; it scores their empty emitted-label contexts
    std::unordered_set<SegmentId> initializedSegments;
    for (auto const& scoringContext : scoringContexts) {
        if (segmentReady(scoringContext->segment) and initializedSegments.insert(scoringContext->segment).second) {
            setupInitialStates(scoringContext->segment);
        }
    }

    /*
     * Identify unique scoring contexts that still need session runs
     */
    contextPreparationTime_.start();
    std::unordered_set<PrefixSpeechLmScoringContextRef, ScoringContextHash, ScoringContextEq> uniqueUncachedScoringContexts;
    for (auto const& scoringContext : scoringContexts) {
        PrefixSpeechLmScoringContextRef context(dynamic_cast<PrefixSpeechLmScoringContext const*>(scoringContext.get()));
        verify(context);
        if (not segmentReady(context->segment)) {
            continue;
        }

        auto& data = segmentData(context->segment);
        if (not context->state and data.stateCache.contains(context)) {
            context->state = *data.stateCache.get(context);
        }

        if (data.scoreCache.contains(context)) {
            continue;
        }

        verify(not context->labelSeq.empty());  // The empty emitted-label context is scored by setupInitialStates().
        uniqueUncachedScoringContexts.emplace(context);
    }
    contextPreparationTime_.stop();

    countUncomputedAccessors(scoringContexts.size() - uniqueUncachedScoringContexts.size());

    /*
     * Fill state and score caches for all uncached scoring contexts
     */
    std::vector<PrefixSpeechLmScoringContextRef> scoringContextBatch;
    scoringContextBatch.reserve(std::min(uniqueUncachedScoringContexts.size(), maxBatchSize_));
    for (auto const& scoringContext : uniqueUncachedScoringContexts) {
        scoringContextBatch.push_back(scoringContext);
        if (scoringContextBatch.size() == maxBatchSize_) {
            cacheStatesAndScores(scoringContextBatch);
            scoringContextBatch.clear();
        }
    }
    cacheStatesAndScores(scoringContextBatch);

    /*
     * Assign scores from cache to result vector
     */
    contextPreparationTime_.start();
    for (size_t i = 0ul; i < scoringContexts.size(); ++i) {
        PrefixSpeechLmScoringContextRef context(dynamic_cast<PrefixSpeechLmScoringContext const*>(scoringContexts[i].get()));
        if (not segmentReady(context->segment)) {
            continue;
        }
        auto scores = segmentData(context->segment).scoreCache.get(context);
        verify(scores);
        auto const& cached = scores->get();
        if (cached.sparse) {
            scoreAccessors[i] = Core::ref(new SparseVectorScoreAccessor(cached.sparse, context->labelSeq.size()));
        }
        else if (cached.plausible) {
            scoreAccessors[i] = Core::ref(new PlausibleScoreAccessor(cached.dense, cached.plausible, context->labelSeq.size()));
        }
        else {
            scoreAccessors[i] = Core::ref(new VectorScoreAccessor(cached.dense, context->labelSeq.size()));
        }
    }
    contextPreparationTime_.stop();

    return scoreAccessors;
}

std::optional<ScoreAccessorRef> PrefixSpeechLmOnnxLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    return computeScoreAccessors({scoringContext})[0];
}

size_t PrefixSpeechLmOnnxLabelScorer::getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const {
    return 0ul;
}

void PrefixSpeechLmOnnxLabelScorer::setupEncoderStatesValue(SegmentId segment) {
    auto& data = segmentData(segment);
    if (not data.encoderStatesValue.empty()) {
        return;
    }

    u32  T                    = bufferSize(segment);
    auto inputFeatureDataView = getInput(segment, 0);
    verify(inputFeatureDataView);

    data.encoderStatesValue = Onnx::Value::createEmpty<f32>({1l, static_cast<int64_t>(T), static_cast<int64_t>(inputFeatureDataView->size())});
    for (size_t t = 0ul; t < T; ++t) {
        inputFeatureDataView = getInput(segment, t);
        verify(inputFeatureDataView);
        std::copy(inputFeatureDataView->data(), inputFeatureDataView->data() + inputFeatureDataView->size(), data.encoderStatesValue.data<f32>(0, t));
    }
}

void PrefixSpeechLmOnnxLabelScorer::setupEncoderStatesSizeValue(SegmentId segment) {
    auto& data = segmentData(segment);
    if (not data.encoderStatesSizeValue.empty()) {
        return;
    }
    data.encoderStatesSizeValue = Onnx::Value::create(std::vector<s32>{static_cast<s32>(bufferSize(segment))});
}

void PrefixSpeechLmOnnxLabelScorer::setupInitialStates(SegmentId segment) {
    auto& data           = segmentData(segment);
    auto  initialContext = Core::ref(dynamic_cast<PrefixSpeechLmScoringContext const*>(getInitialSegmentScoringContext(segment).get()));
    if (data.scoreCache.contains(initialContext)) {
        return;
    }

    auto const& initialPrompt = data.initialPrompt ? *data.initialPrompt : initialPromptLabels_;
    auto const& suffixPrompt  = data.suffixPrompt ? *data.suffixPrompt : suffixPromptLabels_;

    size_t promptLength = initialPrompt.size() + bufferSize(segment) + suffixPrompt.size();
    if (promptLength == 0ul) {
        error("Prefix speech LLM prefill has empty prompt and no encoder states.");
    }

    auto   prefill      = prefillWithStepModel_ ? prefillWithStepModel(segment, initialPrompt, suffixPrompt)
                                                : prefillWithInitializerModel(segment, initialPrompt, suffixPrompt);
    auto&  scores       = prefill.scores;
    auto&  promptStates = prefill.states;
    size_t stateLength  = prefill.length;

    PrefixSpeechLmScoringContextRef parent;
    if (stateManager_->requiresAllParentStates()) {
        verify_eq(promptStates.size(), stateLength);
        for (size_t i = 0ul; i + 1ul < promptStates.size(); ++i) {
            auto state       = std::make_shared<HistoryState>(std::move(promptStates[i]));
            auto context     = Core::ref(new PrefixSpeechLmScoringContext(std::vector<LabelIndex>(), i + 1ul, parent, state));
            context->segment = segment;
            parent           = context;
        }
    }
    else {
        verify_eq(promptStates.size(), 1ul);
    }

    initialContext->historyLength = stateLength;
    initialContext->parent        = parent;
    initialContext->state         = std::make_shared<HistoryState>(std::move(promptStates.back()));

    data.scoreCache.put(initialContext, withPlausibleLabels(scores));
    data.stateCache.put(initialContext, initialContext->state);
}

PrefixSpeechLmOnnxLabelScorer::PrefillResult PrefixSpeechLmOnnxLabelScorer::prefillWithInitializerModel(SegmentId               segment,
                                                                                                        std::vector<s32> const& initialPrompt,
                                                                                                        std::vector<s32> const& suffixPrompt) {
    auto& data = segmentData(segment);

    std::vector<std::pair<std::string, Onnx::Value>> inputs;

    if (initializerInitialPromptName_ != "") {
        inputs.emplace_back(
                initializerInitialPromptName_,
                Onnx::Value::create(
                        initialPrompt.data(),
                        std::vector<s64>{1l, static_cast<s64>(initialPrompt.size())}));
        if (initializerInitialPromptLengthName_ != "") {
            inputs.emplace_back(
                    initializerInitialPromptLengthName_,
                    Onnx::Value::create(
                            std::vector<s32>{static_cast<s32>(initialPrompt.size())}));
        }
    }

    setupEncoderStatesValue(segment);
    inputs.emplace_back(initializerEncoderStatesName_, data.encoderStatesValue);
    if (initializerEncoderStatesSizeName_ != "") {
        setupEncoderStatesSizeValue(segment);
        inputs.emplace_back(initializerEncoderStatesSizeName_, data.encoderStatesSizeValue);
    }

    if (initializerSuffixPromptName_ != "") {
        inputs.emplace_back(
                initializerSuffixPromptName_,
                Onnx::Value::create(
                        suffixPrompt.data(),
                        std::vector<s64>{1l, static_cast<s64>(suffixPrompt.size())}));
        if (initializerSuffixPromptLengthName_ != "") {
            inputs.emplace_back(
                    initializerSuffixPromptLengthName_,
                    Onnx::Value::create(
                            std::vector<s32>{static_cast<s32>(suffixPrompt.size())}));
        }
    }

    std::vector<std::string> targets;
    targets.reserve(stateVariables_.size() + 1ul);
    targets.emplace_back(initializerScoresName_);
    for (auto const& stateVariable : stateVariables_) {
        targets.emplace_back(stateVariable.output_state_key);
    }

    // The initializer model has no state inputs, so its state outputs would go to the host by default. If the state
    // manager keeps the states on the device, write them there directly instead of downloading and re-uploading them.
    std::vector<Onnx::MemoryLocation> outputLocations;
    if (stateManager_->keepsStatesOnDevice() and initializerOnnxModel_->session.usesCuda()) {
        outputLocations.assign(targets.size(), Onnx::MemoryLocation::DEVICE);
        outputLocations.front() = Onnx::MemoryLocation::HOST;  // scores
    }

    std::vector<Onnx::Value> outputs;
    onnxSessionTime_.start();
    initializerOnnxModel_->session.run(std::move(inputs), targets, outputs, outputLocations);
    onnxSessionTime_.stop();

    verify(not stateVariables_.empty());
    verify_ge(outputs.size(), 2ul);
    size_t stateLength = 0ul;
    // Find time dim and take its size as prompt length
    for (size_t d = 1ul; d < stateVariables_.front().shape.size(); ++d) {
        if (stateVariables_.front().shape[d] < 0l) {
            stateLength = outputs[1].dimSize(d);
            break;
        }
    }
    verify_gt(stateLength, 0ul);

    auto scores = std::make_shared<std::vector<Score>>();
    outputs.front().get(0, *scores);

    std::vector<Onnx::Value> stateOutputs(std::make_move_iterator(outputs.begin() + 1), std::make_move_iterator(outputs.end()));
    std::vector<size_t>      suffixLengths{stateLength};
    stateMarshallingTime_.start();
    auto promptStates = stateManager_->splitStates(stateVariables_, suffixLengths, stateOutputs, *stateVectorFactory_);
    stateMarshallingTime_.stop();

    return {std::move(scores), std::move(promptStates), stateLength};
}

PrefixSpeechLmOnnxLabelScorer::PrefillResult PrefixSpeechLmOnnxLabelScorer::runStepModelChunk(std::vector<s32> const&                 tokens,
                                                                                              Onnx::Value const*                      embeds,
                                                                                              std::vector<HistoryState const*> const& prefixStates,
                                                                                              size_t                                  prefixLength,
                                                                                              size_t                                  steeringSlot) {
    std::vector<std::pair<std::string, Onnx::Value>> inputs;
    std::vector<std::string>                         targets;
    std::vector<size_t>                              prefixLengths{prefixLength};
    if (prefixLength == 0ul) {
        // Empty cache: state inputs with time size 0 in host memory
        for (auto const& var : stateVariables_) {
            std::vector<int64_t> dims(var.shape.begin(), var.shape.end());
            dims.front() = 1l;
            for (size_t d = 1ul; d < dims.size(); ++d) {
                if (dims[d] < 0l) {
                    dims[d] = 0l;
                }
            }
            inputs.emplace_back(var.input_state_key, Onnx::Value::createEmpty<f32>(dims));
            targets.emplace_back(var.output_state_key);
        }
    }
    else {
        stateMarshallingTime_.start();
        stateManager_->mergeStates(stateVariables_, prefixLengths, prefixStates, inputs, targets);
        stateMarshallingTime_.stop();
    }

    Onnx::Value tokenValue = Onnx::Value::createEmpty<s32>({1l, static_cast<int64_t>(tokens.size())});
    for (size_t i = 0ul; i < tokens.size(); ++i) {
        tokenValue.data<s32>(0, i)[0] = tokens[i];
    }
    inputs.emplace_back(stepTokenName_, std::move(tokenValue));
    if (stepTokenLengthName_ != "") {
        inputs.emplace_back(stepTokenLengthName_, Onnx::Value::create(std::vector<s32>{static_cast<s32>(tokens.size())}));
    }
    size_t numEmbeds = embeds != nullptr ? static_cast<size_t>(embeds->dimSize(1)) : 0ul;
    inputs.emplace_back(stepEmbedsName_, embeds != nullptr ? *embeds : Onnx::Value::createEmpty<f32>({1l, 0l, stepEmbedsDim_}));
    if (stepEmbedsLengthName_ != "") {
        inputs.emplace_back(stepEmbedsLengthName_, Onnx::Value::create(std::vector<s32>{static_cast<s32>(numEmbeds)}));
    }
    if (stepPrefixLengthName_ != "") {
        inputs.emplace_back(stepPrefixLengthName_, Onnx::Value::create(std::vector<s32>{static_cast<s32>(prefixLengths.front())}));
    }
    addSteeringInputs({static_cast<s32>(steeringSlot)}, inputs);
    targets.emplace(targets.begin(), stepScoresName_);

    // The state outputs of the first call (no state inputs on the device) would go to the host by default
    std::vector<Onnx::MemoryLocation> outputLocations;
    if (stateManager_->keepsStatesOnDevice() and stepOnnxModel_->session.usesCuda()) {
        outputLocations.assign(targets.size(), Onnx::MemoryLocation::DEVICE);
        outputLocations.front() = Onnx::MemoryLocation::HOST;  // scores
    }

    std::vector<Onnx::Value> outputs;
    onnxSessionTime_.start();
    stepOnnxModel_->session.run(std::move(inputs), targets, outputs, outputLocations);
    onnxSessionTime_.stop();

    PrefillResult result;
    result.scores = std::make_shared<std::vector<Score>>();
    outputs.front().get(0, 0, *result.scores);
    result.length = tokens.size() + numEmbeds;

    std::vector<Onnx::Value> stateOutputs(std::make_move_iterator(outputs.begin() + 1), std::make_move_iterator(outputs.end()));
    std::vector<size_t>      suffixLengths{result.length};
    stateMarshallingTime_.start();
    result.states = stateManager_->splitStates(stateVariables_, suffixLengths, stateOutputs, *stateVectorFactory_);
    stateMarshallingTime_.stop();
    return result;
}

PrefixSpeechLmOnnxLabelScorer::PrefillResult PrefixSpeechLmOnnxLabelScorer::prefillWithStepModel(SegmentId               segment,
                                                                                                 std::vector<s32> const& initialPrompt,
                                                                                                 std::vector<s32> const& suffixPrompt) {
    auto& data = segmentData(segment);
    setupEncoderStatesValue(segment);

    // 1. Initial prompt and encoder states, empty cache
    auto prefill = runStepModelChunk(initialPrompt, &data.encoderStatesValue, {}, 0ul, data.steeringSlot);
    if (suffixPrompt.empty()) {
        return prefill;
    }

    // 2. Suffix prompt with the cache of the first call
    std::vector<HistoryState const*> prefixStates;
    if (stateManager_->requiresAllParentStates()) {
        verify_eq(prefill.states.size(), prefill.length);
        for (auto const& state : prefill.states) {
            prefixStates.push_back(&state);
        }
    }
    else {
        verify_eq(prefill.states.size(), 1ul);
        prefixStates.push_back(&prefill.states.back());
    }
    auto suffix = runStepModelChunk(suffixPrompt, nullptr, prefixStates, prefill.length, data.steeringSlot);

    PrefillResult result;
    result.scores = std::move(suffix.scores);
    result.length = prefill.length + suffix.length;
    if (stateManager_->requiresAllParentStates()) {
        result.states = std::move(prefill.states);
        result.states.insert(result.states.end(), std::make_move_iterator(suffix.states.begin()), std::make_move_iterator(suffix.states.end()));
    }
    else {
        result.states = std::move(suffix.states);
    }
    return result;
}

void PrefixSpeechLmOnnxLabelScorer::cacheStatesAndScores(std::vector<PrefixSpeechLmScoringContextRef> const& scoringContextBatch) {
    if (scoringContextBatch.empty()) {
        return;
    }

    std::vector<size_t>              prefixLengths;
    std::vector<HistoryState const*> prefixStates;
    prefixLengths.reserve(scoringContextBatch.size());
    prefixStates.reserve(scoringContextBatch.size());

    for (auto const& context : scoringContextBatch) {
        verify(not context->labelSeq.empty());

        auto parent = context->parent;
        verify(parent);

        if (stateManager_->requiresAllParentStates()) {
            size_t prefixLength = parent->historyLength;
            prefixLengths.push_back(prefixLength);
            prefixStates.resize(prefixStates.size() + prefixLength);

            size_t offset = prefixStates.size() - prefixLength;
            for (size_t i = 0ul; i < prefixLength; ++i) {
                verify(parent);
                verify(parent->state);
                prefixStates[offset + prefixLength - i - 1] = parent->state.get();
                parent                                      = parent->parent;
            }
        }
        else {
            prefixLengths.push_back(parent->historyLength);
            verify(parent->state);
            prefixStates.push_back(parent->state.get());
        }
    }

    std::vector<std::pair<std::string, Onnx::Value>> inputs;
    std::vector<std::string>                         targets;
    stateMarshallingTime_.start();
    stateManager_->mergeStates(stateVariables_, prefixLengths, prefixStates, inputs, targets);
    stateMarshallingTime_.stop();

    Onnx::Value tokens = Onnx::Value::createEmpty<s32>({static_cast<s64>(scoringContextBatch.size()), 1l});
    for (size_t i = 0ul; i < scoringContextBatch.size(); ++i) {
        verify(not scoringContextBatch[i]->labelSeq.empty());
        tokens.data<s32>(i, 0)[0] = static_cast<s32>(scoringContextBatch[i]->labelSeq.back());
    }
    inputs.emplace_back(stepTokenName_, std::move(tokens));

    if (stepTokenLengthName_ != "") {
        inputs.emplace_back(stepTokenLengthName_, Onnx::Value::create(std::vector<s32>(scoringContextBatch.size(), 1)));
    }
    if (stepEmbedsName_ != "") {
        // Combined prefill/step model: no embeddings in a step
        inputs.emplace_back(stepEmbedsName_, Onnx::Value::createEmpty<f32>({static_cast<int64_t>(scoringContextBatch.size()), 0l, stepEmbedsDim_}));
        if (stepEmbedsLengthName_ != "") {
            inputs.emplace_back(stepEmbedsLengthName_, Onnx::Value::create(std::vector<s32>(scoringContextBatch.size(), 0)));
        }
    }
    if (stepPrefixLengthName_ != "") {
        std::vector<s32> stateLengths(prefixLengths.begin(), prefixLengths.end());
        inputs.emplace_back(stepPrefixLengthName_, Onnx::Value::create(stateLengths));
    }
    if (supportsSteering()) {
        std::vector<s32> slots(scoringContextBatch.size(), 0);
        if (steerSearchSteps_) {
            for (size_t i = 0ul; i < scoringContextBatch.size(); ++i) {
                slots[i] = static_cast<s32>(segmentData(scoringContextBatch[i]->segment).steeringSlot);
            }
        }
        addSteeringInputs(slots, inputs);
    }

    // Score outputs first, then the states
    bool   useTopk         = stepTopkScoresName_ != "";
    size_t numScoreOutputs = useTopk ? 2ul : 1ul;
    if (useTopk) {
        targets.insert(targets.begin(), {stepTopkScoresName_, stepTopkIndicesName_});
    }
    else {
        targets.emplace(targets.begin(), stepScoresName_);
    }

    std::vector<Onnx::Value> outputs;
    onnxSessionTime_.start();
    stepOnnxModel_->session.run(std::move(inputs), targets, outputs);
    onnxSessionTime_.stop();

    std::vector<Score> topkScores;
    std::vector<s64>   topkIndices;
    for (size_t b = 0ul; b < scoringContextBatch.size(); ++b) {
        CachedScores cached;
        if (useTopk) {
            outputs[0].get(b, 0, topkScores);
            outputs[1].get(b, 0, topkIndices);
            verify_eq(topkScores.size(), topkIndices.size());

            // Sorted by label (for the lookup in `getScore`); negative labels mark unused entries, duplicates keep the
            // best score
            std::vector<std::pair<LabelIndex, Score>> entries;
            entries.reserve(topkIndices.size());
            for (size_t i = 0ul; i < topkIndices.size(); ++i) {
                if (topkIndices[i] >= 0l) {
                    entries.emplace_back(static_cast<LabelIndex>(topkIndices[i]), topkScores[i]);
                }
            }
            std::sort(entries.begin(), entries.end());
            auto sparse = std::make_shared<PrefixSpeechLmSparseScores>();
            sparse->labels.reserve(entries.size());
            sparse->scores.reserve(entries.size());
            for (auto const& [label, score] : entries) {
                if (not sparse->labels.empty() and sparse->labels.back() == label) {
                    continue;  // sorted by (label, score): the first entry of a label has the best score
                }
                sparse->labels.push_back(label);
                sparse->scores.push_back(score);
            }
            cached.sparse = std::move(sparse);
        }
        else {
            auto dense = std::make_shared<std::vector<Score>>();
            outputs[0].get(b, 0, *dense);
            cached = withPlausibleLabels(std::move(dense));
        }
        segmentData(scoringContextBatch[b]->segment).scoreCache.put(scoringContextBatch[b], std::move(cached));
    }

    std::vector<Onnx::Value> stateOutputs(std::make_move_iterator(outputs.begin() + numScoreOutputs), std::make_move_iterator(outputs.end()));
    std::vector<size_t>      suffixLengths(scoringContextBatch.size(), 1ul);
    stateMarshallingTime_.start();
    auto splitStates = stateManager_->splitStates(stateVariables_, suffixLengths, stateOutputs, *stateVectorFactory_);
    stateMarshallingTime_.stop();
    verify_eq(splitStates.size(), scoringContextBatch.size());
    for (size_t i = 0ul; i < scoringContextBatch.size(); ++i) {
        scoringContextBatch[i]->state = std::make_shared<HistoryState>(std::move(splitStates[i]));
        segmentData(scoringContextBatch[i]->segment).stateCache.put(scoringContextBatch[i], scoringContextBatch[i]->state);
        if (not stateManager_->requiresAllParentStates()) {
            scoringContextBatch[i]->parent.reset();
        }
    }
}

void PrefixSpeechLmOnnxLabelScorer::logScoringBreakdown() const {
    statisticsChannel_ << Core::XmlFull("onnx-session-time", onnxSessionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("state-marshalling-time", stateMarshallingTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("context-preparation-time", contextPreparationTime_.elapsedMilliseconds());
}

}  // namespace Nn
