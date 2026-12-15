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

#include "StatefulTransducerOnnxLabelScorer.hh"

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>

#include <Core/Assertions.hh>
#include <Core/ReferenceCounting.hh>
#include <Core/XmlStream.hh>
#include <Flow/Timestamp.hh>
#include <Math/FastMatrix.hh>
#include <Mm/Module.hh>
#include <Speech/Types.hh>

#include "ScoreAccessor.hh"
#include "ScoringContext.hh"

namespace Nn {

StepOnnxHiddenStateScoringContext::StepOnnxHiddenStateScoringContext()
        : currentStep(0), labelSeq(), hiddenState(), requiresFinalize(false) {}

StepOnnxHiddenStateScoringContext::StepOnnxHiddenStateScoringContext(
        Speech::TimeframeIndex         step,
        std::vector<LabelIndex> const& labelSeq,
        Onnx::OnnxNamedValuesRef       state,
        bool                           requiresFinalize)
        : currentStep(step),
          labelSeq(labelSeq),
          hiddenState(state),
          requiresFinalize(requiresFinalize) {}

bool StepOnnxHiddenStateScoringContext::isEqual(ScoringContextRef const& other) const {
    auto* otherPtr = dynamic_cast<StepOnnxHiddenStateScoringContext const*>(other.get());
    if (otherPtr == nullptr) {
        return false;
    }

    return currentStep == otherPtr->currentStep and labelSeqEqual(labelSeq, otherPtr->labelSeq);
}

size_t StepOnnxHiddenStateScoringContext::hash() const {
    return Core::combineHashes(currentStep, labelSeqHash(labelSeq));
}

/*
 * =======================================
 * == StatefulTransducerOnnxLabelScorer ==
 * =======================================
 */

const Core::ParameterBool StatefulTransducerOnnxLabelScorer::paramBlankUpdatesHistory(
        "blank-updates-history",
        "Whether previously emitted blank labels should be used to update the history.",
        false);

const Core::ParameterBool StatefulTransducerOnnxLabelScorer::paramSilenceUpdatesHistory(
        "silence-updates-history",
        "Whether previously emitted silence labels should be used to update the history.",
        false);

const Core::ParameterBool StatefulTransducerOnnxLabelScorer::paramLoopUpdatesHistory(
        "loop-updates-history",
        "Whether in the case of loop transitions every repeated emission should be used to update the history.",
        false);

const Core::ParameterBool StatefulTransducerOnnxLabelScorer::paramVerticalLabelTransition(
        "vertical-label-transition",
        "Whether (non-blank) label transitions should be vertical, i.e. not increase the time step.",
        false);

const Core::ParameterInt StatefulTransducerOnnxLabelScorer::paramMaxBatchSize(
        "max-batch-size",
        "Max number of hidden-states that can be fed into the scorer ONNX model at once.",
        Core::Type<int>::max);

const Core::ParameterInt StatefulTransducerOnnxLabelScorer::paramMaxCachedScores(
        "max-cached-score-vectors",
        "Maximum size of cache that maps histories to scores. This prevents memory overflow in case of very long audio segments.",
        10000);

// The hidden states and the scores output are not part of the IO spec; they are handled by `Onnx::OnnxInitUpdateScoreBundle`
static const std::vector<Onnx::IOSpecification> scorerModelIoSpec = {
        Onnx::IOSpecification{
                "input-feature",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::FLOAT},
                {{-1, -2}, {1, -2}}}};  // [1, E]

static const std::vector<Onnx::IOSpecification> stateUpdaterModelIoSpec = {
        Onnx::IOSpecification{
                "token",
                Onnx::IODirection::INPUT,
                false,
                {Onnx::ValueType::TENSOR},
                {Onnx::ValueDataType::INT32},
                {{1}, {-1}}}};  // [1] or [B]

StatefulTransducerOnnxLabelScorer::StatefulTransducerOnnxLabelScorer(Core::Configuration const& config, ModelCache& modelCache)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::TRANSDUCER),
          blankUpdatesHistory_(paramBlankUpdatesHistory(config)),
          silenceUpdatesHistory_(paramSilenceUpdatesHistory(config)),
          loopUpdatesHistory_(paramLoopUpdatesHistory(config)),
          verticalLabelTransition_(paramVerticalLabelTransition(config)),
          maxBatchSize_(paramMaxBatchSize(config)),
          maxCachedScores_(paramMaxCachedScores(config)),
          initUpdateScoreBundle_(config, modelCache, {}, stateUpdaterModelIoSpec, scorerModelIoSpec),
          initialHiddenState_(),
          segmentData_() {
    scorerInputFeatureName_ = initUpdateScoreBundle_.scorerOnnxName("input-feature");
    updaterTokenName_       = initUpdateScoreBundle_.stateUpdaterOnnxName("token");
}

StatefulTransducerOnnxLabelScorer::SegmentData::SegmentData(size_t maxCachedScores)
        : scoreCache(maxCachedScores),
          stateCache(maxCachedScores) {}

StatefulTransducerOnnxLabelScorer::SegmentData& StatefulTransducerOnnxLabelScorer::segmentData(SegmentId segment) {
    return segmentData_.try_emplace(segment, maxCachedScores_).first->second;
}

void StatefulTransducerOnnxLabelScorer::addSegment(SegmentId segment) {
    Precursor::addSegment(segment);
    // Create the segment data here, so that it is never inserted while contexts of other segments are processed
    segmentData_.erase(segment);
    segmentData(segment);
}

void StatefulTransducerOnnxLabelScorer::removeSegment(SegmentId segment) {
    Precursor::removeSegment(segment);
    segmentData_.erase(segment);
}

Core::Expected<ScoringContextRef> StatefulTransducerOnnxLabelScorer::getInitialSegmentScoringContext(SegmentId segment) {
    if (not initialHiddenState_) {
        // Running the state initializer is part of computing scores, so it counts towards the scoring time
        Core::StopWatch::Scope timer(scoringTime_);

        initialHiddenState_ = TRY(initUpdateScoreBundle_.initialState());
    }

    auto context     = Core::ref(new StepOnnxHiddenStateScoringContext(0ul, std::vector<LabelIndex>(), initialHiddenState_, false));
    context->segment = segment;
    return context;
}

Core::Expected<ScoringContextRef> StatefulTransducerOnnxLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    bool   pushToken     = false;
    size_t timeIncrement = 0ul;
    switch (transitionType) {
        case TransitionType::BLANK_LOOP:
            pushToken     = blankUpdatesHistory_ and loopUpdatesHistory_;
            timeIncrement = 1ul;
            break;
        case TransitionType::SILENCE_LOOP:
            pushToken     = silenceUpdatesHistory_ and loopUpdatesHistory_;
            timeIncrement = 1ul;
            break;
        case TransitionType::LABEL_TO_BLANK:
        case TransitionType::INITIAL_BLANK:
            pushToken     = blankUpdatesHistory_;
            timeIncrement = 1ul;
            break;
        case TransitionType::LABEL_TO_SILENCE:
        case TransitionType::INITIAL_SILENCE:
            pushToken     = silenceUpdatesHistory_;
            timeIncrement = 1ul;
            break;
        case TransitionType::LABEL_LOOP:
            pushToken     = loopUpdatesHistory_;
            timeIncrement = not verticalLabelTransition_;
            break;
        case TransitionType::BLANK_TO_LABEL:
        case TransitionType::SILENCE_TO_LABEL:
        case TransitionType::LABEL_TO_LABEL:
        case TransitionType::INITIAL_LABEL:
        case TransitionType::SENTENCE_END:
            pushToken     = true;
            timeIncrement = not verticalLabelTransition_;
            break;
        default:
            error() << "Unknown transition type " << transitionType;
    }

    // If scoringContext is not going to be modified, return the original one
    if (not pushToken and timeIncrement == 0ul) {
        return scoringContext;
    }

    StepOnnxHiddenStateScoringContextRef stepOnnxHiddenStateScoringContext(dynamic_cast<StepOnnxHiddenStateScoringContext const*>(scoringContext.get()));
    std::vector<LabelIndex>              newLabelSeq(stepOnnxHiddenStateScoringContext->labelSeq);
    bool                                 requiresFinalize = false;

    if (pushToken) {
        newLabelSeq.push_back(nextToken);
        requiresFinalize = true;
    }

    // Re-use previous hidden-state; if a token was pushed, mark that finalization (i.e. hidden-state update) is required
    auto newScoringContext     = Core::ref(new StepOnnxHiddenStateScoringContext(stepOnnxHiddenStateScoringContext->currentStep + timeIncrement, std::move(newLabelSeq), stepOnnxHiddenStateScoringContext->hiddenState, requiresFinalize));
    newScoringContext->segment = stepOnnxHiddenStateScoringContext->segment;

    // Only look up existing segment data here since this may be called in parallel for different segments
    auto dataIt = segmentData_.find(newScoringContext->segment);
    if (dataIt != segmentData_.end()) {
        auto hiddenState = dataIt->second.stateCache.get(newScoringContext);
        if (hiddenState) {
            newScoringContext->hiddenState      = *hiddenState;
            newScoringContext->requiresFinalize = false;
        }
    }

    return newScoringContext;
}

void StatefulTransducerOnnxLabelScorer::resetInternal() {
    Precursor::resetInternal();
    segmentData_.clear();
}

void StatefulTransducerOnnxLabelScorer::resetStatisticsInternal() {
    Precursor::resetStatisticsInternal();
    initUpdateScoreBundle_.resetTimers();
    stateMarshallingTime_.reset();
    contextPreparationTime_.reset();
}

Core::Expected<std::optional<ScoreAccessorRef>> StatefulTransducerOnnxLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors = TRY(computeScoreAccessors({scoringContext}));
    return scoreAccessors.front();
}

Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> StatefulTransducerOnnxLabelScorer::computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    std::vector<std::optional<ScoreAccessorRef>> scoreAccessors(scoringContexts.size(), std::nullopt);
    if (scoringContexts.empty()) {
        return scoreAccessors;
    }

    // Cast scoring contexts to concrete types
    contextPreparationTime_.start();
    std::vector<StepOnnxHiddenStateScoringContextRef> stepOnnxHiddenStateScoringContexts;
    stepOnnxHiddenStateScoringContexts.reserve(scoringContexts.size());
    for (auto const& scoringContext : scoringContexts) {
        stepOnnxHiddenStateScoringContexts.push_back(Core::ref(dynamic_cast<StepOnnxHiddenStateScoringContext const*>(scoringContext.get())));
    }

    /*
     * Collect all contexts that are based on the same segment and timestep (-> same input feature) and
     * group them together
     */
    std::map<std::pair<SegmentId, size_t>, std::vector<size_t>> contextsWithInput;  // Maps segment and timestep to list of all indices of contexts with that input

    for (size_t contextIndex = 0ul; contextIndex < scoringContexts.size(); ++contextIndex) {
        auto const& context = stepOnnxHiddenStateScoringContexts[contextIndex];
        auto        step    = context->currentStep;

        if (not getInput(context->segment, step)) {
            // If input is not available, this context can't be forwarded
            continue;
        }

        // Create new vector if step value isn't present in map yet
        auto [it, inserted] = contextsWithInput.emplace(std::make_pair(context->segment, static_cast<size_t>(step)), std::vector<size_t>());
        it->second.push_back(contextIndex);
    }

    contextPreparationTime_.stop();

    /*
     * Iterate over distinct timesteps
     */
    size_t           numComputed = 0ul;
    ResolvedStateMap resolvedStates;
    ResolvedScoreMap resolvedScores;
    for (auto const& [input, contextIndices] : contextsWithInput) {
        auto& data = segmentData(input.first);

        /*
         * Identify unique scoring contexts that still need session runs
         */
        contextPreparationTime_.start();
        std::unordered_set<StepOnnxHiddenStateScoringContextRef, ScoringContextHash, ScoringContextEq> uniqueUncachedScoringContexts;

        for (auto contextIndex : contextIndices) {
            auto const& scoringContextRef = stepOnnxHiddenStateScoringContexts[contextIndex];

            // Take states of non-finalized contexts out of the state cache now, as later insertions could evict them
            bool stateMissing = false;
            if (scoringContextRef->requiresFinalize and resolvedStates.find(scoringContextRef) == resolvedStates.end()) {
                auto cachedHiddenState = data.stateCache.get(scoringContextRef);
                if (cachedHiddenState) {
                    resolvedStates.emplace(scoringContextRef, *cachedHiddenState);
                }
                else {
                    stateMissing = true;
                }
            }

            // Take cached scores out now for the same reason
            if (not stateMissing and resolvedScores.find(scoringContextRef) == resolvedScores.end()) {
                auto cachedScores = data.scoreCache.get(scoringContextRef);
                if (cachedScores) {
                    resolvedScores.emplace(scoringContextRef, *cachedScores);
                }
            }

            if (stateMissing or resolvedScores.find(scoringContextRef) == resolvedScores.end()) {
                // Group by unique scoringContext
                uniqueUncachedScoringContexts.emplace(scoringContextRef);
            }
        }
        contextPreparationTime_.stop();
        numComputed += uniqueUncachedScoringContexts.size();

        if (uniqueUncachedScoringContexts.empty()) {
            continue;
        }

        std::vector<StepOnnxHiddenStateScoringContextRef> scoringContextBatch;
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
    }

    countUncomputedAccessors(scoringContexts.size() - numComputed);

    /*
     * Assign resolved states to scoring contexts and resolved scores to result vector
     */
    contextPreparationTime_.start();
    for (size_t contextIndex = 0ul; contextIndex < scoringContexts.size(); ++contextIndex) {
        auto const& scoringContext = stepOnnxHiddenStateScoringContexts[contextIndex];

        if (not getInput(scoringContext->segment, scoringContext->currentStep)) {
            continue;
        }

        if (scoringContext->requiresFinalize) {
            auto hiddenState = resolvedStates.find(scoringContext);
            if (hiddenState == resolvedStates.end()) {
                contextPreparationTime_.stop();
                return std::unexpected(Core::Status(Core::StatusCode::Internal, "No hidden state computed for scoring context"));
            }
            scoringContext->hiddenState      = hiddenState->second;
            scoringContext->requiresFinalize = false;
        }

        auto scoreVec = resolvedScores.find(scoringContext);
        if (scoreVec == resolvedScores.end()) {
            contextPreparationTime_.stop();
            return std::unexpected(Core::Status(Core::StatusCode::Internal, "No scores computed for scoring context"));
        }
        scoreAccessors[contextIndex] = Core::ref(new VectorScoreAccessor(scoreVec->second, scoringContext->currentStep));
    }
    contextPreparationTime_.stop();

    return scoreAccessors;
}

size_t StatefulTransducerOnnxLabelScorer::getMinActiveInputIndex(Core::CollapsedVector<ScoringContextRef> const& activeContexts) const {
    auto minTimeIndex = Core::Type<Speech::TimeframeIndex>::max;
    for (auto const& context : activeContexts.internalData()) {
        StepOnnxHiddenStateScoringContextRef stepHistory(dynamic_cast<StepOnnxHiddenStateScoringContext const*>(context.get()));
        minTimeIndex = std::min(minTimeIndex, stepHistory->currentStep);
    }

    return minTimeIndex;
}

Core::Status StatefulTransducerOnnxLabelScorer::cacheScores(std::vector<StepOnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap const& resolvedStates, ResolvedScoreMap& resolvedScores) {
    if (scoringContextBatch.empty()) {
        return Core::Status();
    }

    std::vector<Onnx::OnnxNamedValuesRef>          hiddenStates;
    Onnx::OnnxInitUpdateScoreBundle::SessionInputs sessionInputs;
    {
        Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);

        /*
         * Collect the hidden state of each scoring context in the batch
         */
        hiddenStates.reserve(scoringContextBatch.size());
        for (auto const& scoringContext : scoringContextBatch) {
            if (scoringContext->requiresFinalize) {
                hiddenStates.push_back(resolvedStates.at(scoringContext));
            }
            else {
                hiddenStates.push_back(scoringContext->hiddenState);
            }
        }

        /*
         * All scoring contexts in the batch are based on the same segment and timestep and thus share the same input feature
         */
        auto                 inputFeatureDataView = getInput(scoringContextBatch.front()->segment, scoringContextBatch.front()->currentStep);
        f32 const*           inputFeatureData     = inputFeatureDataView->data();
        std::vector<int64_t> inputFeatureShape    = {1ul, static_cast<int64_t>(inputFeatureDataView->size())};
        sessionInputs.emplace_back(scorerInputFeatureName_, Onnx::Value::create(inputFeatureData, inputFeatureShape));
    }

    /*
     * Run scorer and put resulting scores into cache map and resolved scores
     */
    std::vector<std::shared_ptr<std::vector<Score>>> scoreVecs = TRY(initUpdateScoreBundle_.scores(hiddenStates, std::move(sessionInputs)));
    verify(scoreVecs.size() == scoringContextBatch.size());

    Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);
    for (size_t b = 0ul; b < scoringContextBatch.size(); ++b) {
        segmentData(scoringContextBatch[b]->segment).scoreCache.put(scoringContextBatch[b], scoreVecs[b]);
        resolvedScores.emplace(scoringContextBatch[b], scoreVecs[b]);
    }
    return Core::Status();
}

Core::Expected<std::vector<Onnx::OnnxNamedValuesRef>> StatefulTransducerOnnxLabelScorer::updatedHiddenStates(std::vector<Onnx::OnnxNamedValuesRef> const& hiddenStatesBatch, std::vector<s32> nextTokensBatch) {
    Onnx::OnnxInitUpdateScoreBundle::SessionInputs sessionInputs;
    {
        Core::StopWatch::Scope marshallingTimer(stateMarshallingTime_);
        sessionInputs.emplace_back(updaterTokenName_, Onnx::Value::create(nextTokensBatch));
    }

    return initUpdateScoreBundle_.updatedStates(hiddenStatesBatch, std::move(sessionInputs));
}

Core::Status StatefulTransducerOnnxLabelScorer::cacheStates(std::vector<StepOnnxHiddenStateScoringContextRef> const& scoringContextBatch, ResolvedStateMap& resolvedStates) {
    std::vector<StepOnnxHiddenStateScoringContextRef> nonFinalizedContexts;
    std::vector<Onnx::OnnxNamedValuesRef>             hiddenStates;
    std::vector<s32>                                  nextTokens;
    for (auto const& scoringContext : scoringContextBatch) {
        if (not scoringContext->requiresFinalize or resolvedStates.find(scoringContext) != resolvedStates.end()) {
            continue;
        }
        nonFinalizedContexts.push_back(scoringContext);
        verify(scoringContext->hiddenState);
        hiddenStates.push_back(scoringContext->hiddenState);
        verify(not scoringContext->labelSeq.empty());
        nextTokens.push_back(scoringContext->labelSeq.back());
    }

    // If no scoring contexts need finalization, nothing has to be done
    if (nonFinalizedContexts.empty()) {
        return Core::Status();
    }

    std::vector<Onnx::OnnxNamedValuesRef> newHiddenStates = TRY(updatedHiddenStates(hiddenStates, nextTokens));
    verify(newHiddenStates.size() == nonFinalizedContexts.size());

    for (size_t i = 0ul; i < nonFinalizedContexts.size(); ++i) {
        segmentData(nonFinalizedContexts[i]->segment).stateCache.put(nonFinalizedContexts[i], newHiddenStates[i]);
        resolvedStates.emplace(nonFinalizedContexts[i], newHiddenStates[i]);
    }
    return Core::Status();
}

void StatefulTransducerOnnxLabelScorer::logScoringBreakdown() const {
    auto stateUpdateSessionTime = initUpdateScoreBundle_.initializerSessionTime().elapsedMilliseconds() + initUpdateScoreBundle_.updaterSessionTime().elapsedMilliseconds();
    auto stateMarshallingTime   = stateMarshallingTime_.elapsedMilliseconds() + initUpdateScoreBundle_.marshallingTime().elapsedMilliseconds();

    statisticsChannel_ << Core::XmlFull("state-update-session-time", stateUpdateSessionTime);
    statisticsChannel_ << Core::XmlFull("scorer-session-time", initUpdateScoreBundle_.scorerSessionTime().elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("state-marshalling-time", stateMarshallingTime);
    statisticsChannel_ << Core::XmlFull("context-preparation-time", contextPreparationTime_.elapsedMilliseconds());
}

}  // namespace Nn
