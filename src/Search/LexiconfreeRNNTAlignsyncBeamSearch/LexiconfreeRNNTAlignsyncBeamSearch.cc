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

#include "LexiconfreeRNNTAlignsyncBeamSearch.hh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Math/Utilities.hh>
#include <Search/Helpers.hh>
#include <Search/StableDelayPruning.hh>

namespace Search {

namespace {

enum RecombinationMode {
    RecombinationModeOff,
    RecombinationModeSum,
    RecombinationModeViterbi,
};

}  // namespace

/*
 * =======================
 * === LabelHypothesis ===
 * =======================
 */

LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          numLabelsSinceBlank(0ul),
          length(1ul),
          score(0.0),
          scaledScore(0.0),
          outputTokens(),
          outputTokensHash(0ul),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {}))) {}

LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis const&    base,
        LexiconfreeRNNTAlignsyncBeamSearch::ExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                     newScoringContexts,
        float                                                         lengthNormScale)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          numLabelsSinceBlank(base.numLabelsSinceBlank),
          length(base.length),
          score(extension.score),
          scaledScore(),
          outputTokens(base.outputTokens),
          outputTokensHash(base.outputTokensHash),
          trace() {
    switch (extension.transitionType) {
        case Nn::TransitionType::INITIAL_LABEL:
        case Nn::TransitionType::LABEL_TO_LABEL:
        case Nn::TransitionType::BLANK_TO_LABEL:
            ++numLabelsSinceBlank;
            ++length;
            break;
        default:
            numLabelsSinceBlank = 0ul;
            break;
    }
    scaledScore = score / std::pow(length, lengthNormScale);

    // A blank loop extends the current blank item instead of appending a new one
    auto predecessor = extension.transitionType == Nn::TransitionType::BLANK_LOOP ? base.trace->predecessor : base.trace;

    // Blank and labels end after the frame they were scored at, sentence-end at that frame. Items scored at the same frame
    // as the previous one end at the same time as it.
    auto frameEnd  = extension.transitionType == Nn::TransitionType::SENTENCE_END ? extension.timeframe : extension.timeframe + 1;
    auto timeframe = std::max(base.trace->time, frameEnd);
    trace          = Core::ref(new LatticeTrace(
            predecessor,
            extension.pron,
            timeframe,
            {score, 0},
            {}));
}

std::string LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis::toString() const {
    std::stringstream ss;
    ss << "Score: " << score << ", traceback: ";

    auto traceback = trace->performTraceback();

    for (auto& item : *traceback) {
        if (item.pronunciation and item.pronunciation->lemma()) {
            ss << item.pronunciation->lemma()->symbol() << " ";
        }
    }
    return ss.str();
}

/*
 * ==========================================
 * === LexiconfreeRNNTAlignsyncBeamSearch ===
 * ==========================================
 */

const Core::ParameterIntVector LexiconfreeRNNTAlignsyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of active hypotheses in the search beam and also of terminated hypotheses, which are limited separately."
        " Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterFloatVector LexiconfreeRNNTAlignsyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune active hypotheses with a score that is at least this much worse than the best hypothesis and terminated hypotheses"
        " that are at least this much worse than the best terminated hypothesis."
        " If length normalization is enabled, the score threshold is added to the raw score before normalization."
        " Pruning is applied after each intermediate label scorer."
        " If not set, no score pruning will be done.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool LexiconfreeRNNTAlignsyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterFloat LexiconfreeRNNTAlignsyncBeamSearch::paramLengthNormScale(
        "length-norm-scale",
        "Exponent of length for the hypothesis length normalization. Scaled scores are computed as score / length^length_norm_scale.",
        0.0);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramMaxLabelsPerFrame(
        "max-labels-per-timeframe",
        "Maximum number of non-blank labels per hypothesis in one timeframe, i.e. between two blanks.",
        10,
        1);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramMaxExtensionsPerHyp(
        "max-extensions-per-hyp",
        "Maximum number of label extensions per hypothesis in addition to blank, taking the best labels according to the first label scorer."
        " If not set, this defaults to the first max-beam-size unless the first score-threshold is set, in which case it is not limited."
        " With enable-histogram-pruning=false the default does not change the best hypotheses; with histogram pruning"
        " the kept set can shift slightly. With a single label scorer, lattices can become sparser.",
        Core::Type<s32>::max,
        1);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramBlankLabelIndex(
        "blank-label-index",
        "Index of the blank label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='blank'`.",
        Nn::invalidLabelIndex);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramSentenceEndLabelIndex(
        "sentence-end-label-index",
        "Index of the sentence end label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='sentence-end'` or `special='sentence-boundary'`. If not set, the search will not use sentence end.",
        Nn::invalidLabelIndex);

const Core::ParameterBool LexiconfreeRNNTAlignsyncBeamSearch::paramSentenceEndFallBack(
        "sentence-end-fall-back",
        "Keep the active hypotheses instead of producing an empty hypothesis if no hypothesis could be terminated by the end of a segment.",
        true);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramMaximumStableDelay(
        "maximum-stable-delay",
        "Introduce a cutoff point at `current-time` - `delay`, where `current-time` is the latest frame reached by any hypothesis."
        " Every hypothesis that disagrees with the current best anywhere before the cutoff gets pruned."
        " This way words in the traceback become stable after at most `delay` frames.",
        Core::Type<int>::max,
        0);

const Core::ParameterInt LexiconfreeRNNTAlignsyncBeamSearch::paramMaximumStableDelayPruningInterval(
        "maximum-stable-delay-pruning-interval",
        "Interval of search steps after which the maximum-stable-delay-pruning gets applied.",
        10,
        1);

const Core::Choice LexiconfreeRNNTAlignsyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "sum", RecombinationModeSum,
        "viterbi", RecombinationModeViterbi,
        Core::Choice::endMark());

const Core::ParameterChoice LexiconfreeRNNTAlignsyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined and how: by summing "
        "their probabilities via log-sum-exp (sum) or by keeping only the better-scoring one (Viterbi).",
        RecombinationModeViterbi);

LexiconfreeRNNTAlignsyncBeamSearch::LexiconfreeRNNTAlignsyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          scoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          lengthNormScale_(paramLengthNormScale(config)),
          maxLabelsPerFrame_(paramMaxLabelsPerFrame(config)),
          maxExtensionsPerHyp_(Core::Type<size_t>::max),
          blankLabelIndex_(paramBlankLabelIndex(config)),
          sentenceEndLabelIndex_(paramSentenceEndLabelIndex(config)),
          useSentenceEnd_(false),
          sentenceEndFallback_(paramSentenceEndFallBack(config)),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
          maximumStableDelay_(paramMaximumStableDelay(config)),
          maximumStableDelayPruningInterval_(paramMaximumStableDelayPruningInterval(config)),
          recombinationMode_(paramRecombinationMode(config)),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          debugChannel_(config, "debug"),
          modelCombinationStatus_(Core::StatusCode::FailedPrecondition, "No model combination has been set"),
          beam_(1ul),
          numInputHyps_("num-input-hyps"),
          numExtensionsAfterPrePruning_("num-extensions-after-pre-pruning"),
          numTerminatedHypsAfterRecombination_("num-terminated-hyps-after-recombination"),
          numTerminatedHypsAfterBeamPruning_("num-terminated-hyps-after-beam-pruning"),
          numActiveHypsAfterRecombination_("num-active-hyps-after-recombination"),
          numActiveHypsAfterBeamPruning_("num-active-hyps-after-beam-pruning"),
          currentSearchStep_(0ul),
          expectMoreFeatures_(true),
          finishedSegment_(false),
          searchStepsOpen_(false),
          stepStatisticsOpen_(false) {
    auto maxBeamSizes = paramMaxBeamSizes(config);
    maxBeamSizes_.assign(maxBeamSizes.begin(), maxBeamSizes.end());

    auto scoreThresholds = paramScoreThresholds(config);
    scoreThresholds_.assign(scoreThresholds.begin(), scoreThresholds.end());
    // Fill up with default value
    if (scoreThresholds_.size() < maxBeamSizes_.size()) {
        scoreThresholds_.resize(maxBeamSizes_.size(), Core::Type<Score>::max);
    }

    // Extensions are created by the first scorer, so only its settings matter
    if (paramMaxExtensionsPerHyp(config) != Core::Type<s32>::max) {
        maxExtensionsPerHyp_ = paramMaxExtensionsPerHyp(config);
    }
    else if (not maxBeamSizes_.empty() and scoreThresholds_.front() == Core::Type<Score>::max) {
        maxExtensionsPerHyp_ = maxBeamSizes_.front();
    }
}

Speech::ModelCombination::Mode LexiconfreeRNNTAlignsyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon;
}

bool LexiconfreeRNNTAlignsyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_      = modelCombination.lexicon();
    labelScorers_ = modelCombination.labelScorers();

    allTokens_.clear();
    auto const lemmaRange = lexicon_->lemmas();
    for (auto lemmaIt = lemmaRange.first; lemmaIt != lemmaRange.second; ++lemmaIt) {
        allTokens_.push_back((*lemmaIt)->id());
    }

    // Per-scorer timers and statistics are indexed by label scorer. All statistics entries
    // share one name; the scorer is written as an attribute.
    numHypsAfterIntermediatePruning_.resize(labelScorers_.size(), Core::Statistics<u32>("num-hyps-after-intermediate-pruning"));
    scoreAndPruneExtensionsTimes_.resize(labelScorers_.size());
    scoringTimes_.resize(labelScorers_.size());
    scoreReadoutTimes_.resize(labelScorers_.size());
    intermediatePruningTimes_.resize(labelScorers_.size());

    // The index of a special label is taken from the lexicon unless it is configured
    auto resolveLabelIndex = [this](Nn::LabelIndex& labelIndex, Bliss::Lemma const* lemma, std::string const& name) {
        if (lemma and labelIndex == Nn::invalidLabelIndex) {
            labelIndex = lemma->id();
            log() << "Use " << name << " index " << labelIndex << " inferred from lexicon";
        }
        else if (labelIndex != Nn::invalidLabelIndex) {
            log() << "Use " << name << " label with index " << labelIndex;
            if (lemma and labelIndex != static_cast<Nn::LabelIndex>(lemma->id())) {
                warning() << "Lemma for " << name << " exists in lexicon with id " << lemma->id() << " but is overwritten by config parameter with value " << labelIndex;
            }
        }
    };
    resolveLabelIndex(blankLabelIndex_, lexicon_->specialLemma("blank"), "blank");
    Bliss::Lemma const* sentenceEndLemma = lexicon_->specialLemma("sentence-end");
    if (not sentenceEndLemma) {
        sentenceEndLemma = lexicon_->specialLemma("sentence-boundary");
    }
    resolveLabelIndex(sentenceEndLabelIndex_, sentenceEndLemma, "sentence-end");
    useSentenceEnd_ = sentenceEndLabelIndex_ != Nn::invalidLabelIndex;

    if (labelScorers_.size() < maxBeamSizes_.size()) {
        warning() << "Number of label scorers (" << labelScorers_.size() << ") is less than number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }

    modelCombinationStatus_ = checkModelCombination();
    return modelCombinationStatus_.ok();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::checkModelCombination() const {
    auto invalid = [](std::string const& message) {
        return Core::Status(Core::StatusCode::InvalidArgument, message);
    };

    if (labelScorers_.empty()) {
        return invalid("The search needs at least one label scorer");
    }
    if (labelScorers_.size() > maxBeamSizes_.size()) {
        return invalid("Number of label scorers (" + std::to_string(labelScorers_.size()) + ") exceeds number of configured max beam sizes (" + std::to_string(maxBeamSizes_.size()) + ")");
    }
    if (blankLabelIndex_ == Nn::invalidLabelIndex) {
        return invalid("Blank label index is not defined and cannot be inferred from the lexicon");
    }
    if (blankLabelIndex_ >= allTokens_.size()) {
        return invalid("Blank label index " + std::to_string(blankLabelIndex_) + " has no lemma in the lexicon");
    }
    if (useSentenceEnd_ and sentenceEndLabelIndex_ >= allTokens_.size()) {
        return invalid("Sentence-end label index " + std::to_string(sentenceEndLabelIndex_) + " has no lemma in the lexicon");
    }
    if (blankLabelIndex_ == sentenceEndLabelIndex_) {
        return invalid("Blank and sentence-end have the same label index " + std::to_string(blankLabelIndex_));
    }
    return Core::Status();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
    // A previous segment that failed or was never finished may have left its elements open
    closeStepStatistics();
    closeSearchSteps();

    initializationTime_.reset();
    featureProcessingTime_.reset();
    recognitionTime_.reset();
    for (auto* timers : {&scoreAndPruneExtensionsTimes_, &scoringTimes_, &scoreReadoutTimes_, &intermediatePruningTimes_}) {
        for (auto& timer : *timers) {
            timer.reset();
        }
    }
    buildNewBeamTime_.reset();
    terminationTime_.reset();
    recombinationTime_.reset();
    beamPruningTime_.reset();
    for (auto& stat : numHypsAfterIntermediatePruning_) {
        stat.clear();
    }
    numInputHyps_.clear();
    numExtensionsAfterPrePruning_.clear();
    numTerminatedHypsAfterRecombination_.clear();
    numTerminatedHypsAfterBeamPruning_.clear();
    numActiveHypsAfterRecombination_.clear();
    numActiveHypsAfterBeamPruning_.clear();

    Core::StopWatch::Scope timer(initializationTime_);

    // Reset beam to a single empty hypothesis
    commonPrefixCache_.reset();
    terminatedHyps_.clear();
    impossibleEndHyps_.clear();
    beam_.clear();
    beam_.push_back(LabelHypothesis());

    currentSearchStep_  = 0ul;
    expectMoreFeatures_ = true;
    finishedSegment_    = false;

    TRY(modelCombinationStatus_);

    for (auto& labelScorer : labelScorers_) {
        labelScorer->reset();
    }
    for (auto& labelScorer : labelScorers_) {
        beam_.front().scoringContexts.push_back(TRY(labelScorer->getInitialScoringContext()));
    }

    openSearchSteps();
    return Core::Status();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::finishSegment() {
    featureProcessingTime_.start();
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->signalNoMoreFeatures();
        if (not status.ok()) {
            featureProcessingTime_.stop();
            return closeSearchStepsOnError(status);
        }
    }
    featureProcessingTime_.stop();
    expectMoreFeatures_ = false;

    auto numSteps = decodeManySteps();
    if (not numSteps) {
        return closeSearchStepsOnError(numSteps.error());
    }
    applySentenceEndFallback();
    finishedSegment_ = true;
    closeSearchSteps();
    logStatistics();
    return Core::Status();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::putFeature(Nn::DataView const& feature) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInput(feature);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInputs(features, nTimesteps);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Ref<const Traceback> LexiconfreeRNNTAlignsyncBeamSearch::getCurrentBestTraceback() const {
    return getBestHypothesis().trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> LexiconfreeRNNTAlignsyncBeamSearch::getCurrentBestWordLattice() const {
    auto&        bestHypothesis = getBestHypothesis();
    LatticeTrace endTrace(bestHypothesis.trace, 0, bestHypothesis.trace->time + 1, bestHypothesis.trace->score, {});

    for (auto const& hyp : getOutputHypotheses()) {
        // The best hypothesis is already represented in endTrace
        if (&hyp == &bestHypothesis) {
            continue;
        }
        auto siblingTrace = Core::ref(new LatticeTrace(hyp.trace, 0, hyp.trace->time, hyp.trace->score, {}));
        endTrace.appendSiblingToChain(siblingTrace);
    }

    return endTrace.buildWordLattice(lexicon_);
}

Core::Ref<const LatticeTrace> LexiconfreeRNNTAlignsyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getBestHypothesis().trace;
}

Core::Ref<const LatticeTrace> LexiconfreeRNNTAlignsyncBeamSearch::getCommonPrefix() const {
    auto prefix = commonPrefixCache_.commonPrefix(getAllTraces());
    if (not prefix) {
        warning("Common prefix of all traces is a sentinel value");
    }

    return prefix;
}

void LexiconfreeRNNTAlignsyncBeamSearch::cutTracesBefore(Core::Ref<const LatticeTrace> const& trace) {
    if (not trace) {
        return;
    }
    auto traces = getAllTraces();
    // The traces belong to the search, which only hands them out as const
    cutHistoryBefore(const_cast<LatticeTrace&>(*trace), traces);
}

Core::Expected<bool> LexiconfreeRNNTAlignsyncBeamSearch::decodeStep() {
    if (finishedSegment_ or beam_.empty()) {
        return false;
    }

    recognitionTime_.start();

    // End the step early, either without result or with an error
    auto abortStep = [this](Core::Status status = Core::Status()) -> Core::Expected<bool> {
        closeStepStatistics();
        recognitionTime_.stop();
        if (not status.ok()) {
            return std::unexpected(closeSearchStepsOnError(std::move(status)));
        }
        return false;
    };

    auto scored = scoreAndPruneExtensions();
    if (not scored) {
        return abortStep(scored.error());
    }
    if (not *scored) {
        return abortStep();
    }

    bool anyTerminated = std::find(hypIsUnscorable_.begin(), hypIsUnscorable_.end(), true) != hypIsUnscorable_.end();
    if (extensions_.empty() and not anyTerminated) {
        // All extensions are impossible. Without terminated hypotheses, the active ones remain as result
        if (not terminatedHyps_.empty()) {
            beam_.clear();
        }
        return abortStep();
    }

    buildNewBeamTime_.start();
    auto status = buildNewBeamFromExtensions();
    buildNewBeamTime_.stop();
    if (not status.ok()) {
        return abortStep(status);
    }

    if (anyTerminated) {
        terminationTime_.start();
        status = terminateHypotheses();
        terminationTime_.stop();
        if (not status.ok()) {
            return abortStep(status);
        }
    }

    recombinationTime_.start();
    recombination(newBeam_);
    if (anyTerminated) {
        recombination(terminatedHyps_);
        recombination(impossibleEndHyps_);
    }
    recombinationTime_.stop();
    numTerminatedHypsAfterRecombination_ += terminatedHyps_.size();
    numActiveHypsAfterRecombination_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-recombination", terminatedHyps_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-recombination", newBeam_.size());
    }

    beamPruningTime_.start();
    pruneHypotheses();
    beamPruningTime_.stop();
    numTerminatedHypsAfterBeamPruning_ += terminatedHyps_.size();
    numActiveHypsAfterBeamPruning_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-beam-pruning", terminatedHyps_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-beam-pruning", newBeam_.size());
    }

    beam_.swap(newBeam_);

    ++currentSearchStep_;

    if (currentSearchStep_ % cacheCleanupInterval_ == 0) {
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            Core::CollapsedVector<Nn::ScoringContextRef> activeContexts;
            for (auto const& hyp : beam_) {
                activeContexts.push_back(hyp.scoringContexts[scorerIdx]);
            }
            labelScorers_[scorerIdx]->cleanupCaches(activeContexts);
        }
    }
    if (currentSearchStep_ % maximumStableDelayPruningInterval_ == 0) {
        beamPruningTime_.start();
        maximumStableDelayPruning();
        beamPruningTime_.stop();
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-maximum-stable-delay-pruning", beam_.size() + terminatedHyps_.size());
        }
    }

    recognitionTime_.stop();

    logStepStatistics();
    return true;
}

std::vector<LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis> const& LexiconfreeRNNTAlignsyncBeamSearch::getOutputHypotheses() const {
    return terminatedHyps_.empty() ? beam_ : terminatedHyps_;
}

LexiconfreeRNNTAlignsyncBeamSearch::LabelHypothesis const& LexiconfreeRNNTAlignsyncBeamSearch::getBestHypothesis() const {
    auto const& hypotheses = getOutputHypotheses();
    verify(not hypotheses.empty());

    return *std::min_element(hypotheses.begin(), hypotheses.end());
}

std::vector<Core::Ref<LatticeTrace>> LexiconfreeRNNTAlignsyncBeamSearch::getAllTraces() const {
    std::vector<Core::Ref<LatticeTrace>> traces;
    traces.reserve(beam_.size() + terminatedHyps_.size());
    for (auto const* hypotheses : {&beam_, &terminatedHyps_}) {
        for (auto const& hyp : *hypotheses) {
            traces.push_back(hyp.trace);
        }
    }
    return traces;
}

void LexiconfreeRNNTAlignsyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }
}

void LexiconfreeRNNTAlignsyncBeamSearch::logOwnStatistics() const {
    if (not statisticsChannel_.isOpen()) {
        return;
    }

    statisticsChannel_ << Core::XmlOpen("timing-statistics") + Core::XmlAttribute("unit", "milliseconds");
    statisticsChannel_ << Core::XmlFull("initialization-time", initializationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("feature-processing-time", featureProcessingTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("recognition-time") + Core::XmlAttribute("total", recognitionTime_.elapsedMilliseconds());
    for (size_t i = 0ul; i < scoreAndPruneExtensionsTimes_.size(); ++i) {
        statisticsChannel_ << Core::XmlOpen("score-and-prune-extensions-time") + Core::XmlAttribute("scorer", i + 1) + Core::XmlAttribute("total", scoreAndPruneExtensionsTimes_[i].elapsedMilliseconds());
        statisticsChannel_ << Core::XmlFull("scoring-time", scoringTimes_[i].elapsedMilliseconds());
        statisticsChannel_ << Core::XmlFull("score-readout-time", scoreReadoutTimes_[i].elapsedMilliseconds());
        statisticsChannel_ << Core::XmlFull("intermediate-pruning-time", intermediatePruningTimes_[i].elapsedMilliseconds());
        statisticsChannel_ << Core::XmlClose("score-and-prune-extensions-time");
    }
    statisticsChannel_ << Core::XmlFull("build-new-beam-time", buildNewBeamTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("termination-time", terminationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("recombination-time", recombinationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("beam-pruning-time", beamPruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("recognition-time");
    statisticsChannel_ << Core::XmlClose("timing-statistics");
    statisticsChannel_ << Core::XmlOpen("search-statistics");
    numInputHyps_.write(statisticsChannel_);
    numExtensionsAfterPrePruning_.write(statisticsChannel_);
    for (size_t i = 0ul; i < numHypsAfterIntermediatePruning_.size(); ++i) {
        numHypsAfterIntermediatePruning_[i].write(statisticsChannel_, {Core::XmlAttribute("scorer", i + 1)});
    }
    numTerminatedHypsAfterRecombination_.write(statisticsChannel_);
    numTerminatedHypsAfterBeamPruning_.write(statisticsChannel_);
    numActiveHypsAfterRecombination_.write(statisticsChannel_);
    numActiveHypsAfterBeamPruning_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Nn::TransitionType LexiconfreeRNNTAlignsyncBeamSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const {
    bool nextIsBlank = nextLabel == blankLabelIndex_;

    if (prevLabel == Nn::invalidLabelIndex) {
        return nextIsBlank ? Nn::TransitionType::INITIAL_BLANK : Nn::TransitionType::INITIAL_LABEL;
    }
    if (prevLabel == blankLabelIndex_) {
        return nextIsBlank ? Nn::TransitionType::BLANK_LOOP : Nn::TransitionType::BLANK_TO_LABEL;
    }
    return nextIsBlank ? Nn::TransitionType::LABEL_TO_BLANK : Nn::TransitionType::LABEL_TO_LABEL;
}

Core::Expected<bool> LexiconfreeRNNTAlignsyncBeamSearch::scoreAndPruneExtensions() {
    /*
     * We collect the scoring contexts that need to be passed to the LabelScorer into `scoringContexts_`.
     * `hypIndexToContextIndexMap_` maps a beam index to the position of its context in `scoringContexts_`,
     * i.e. beam_[i].scoringContexts.front() == scoringContexts_[hypIndexToContextIndexMap_[i]].
     * For the first label scorer this is just the identity mapping (hypIndexToContextIndexMap_[i] == i). For each
     * subsequent scorer the list is rebuilt by `prepareNextScoringContexts`.
     */
    extensions_.clear();
    hypIsUnscorable_.assign(beam_.size(), false);
    scoringContexts_.clear();
    scoringContexts_.reserve(beam_.size());
    hypIndexToContextIndexMap_.resize(beam_.size());
    std::iota(hypIndexToContextIndexMap_.begin(), hypIndexToContextIndexMap_.end(), 0);

    for (auto const& hyp : beam_) {
        scoringContexts_.push_back(hyp.scoringContexts.front());
    }

    for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
        Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_[scorerIdx]);
        bool                   isLastScorer = scorerIdx + 1ul == labelScorers_.size();

        std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors;
        {
            Core::StopWatch::Scope scoringTimer(scoringTimes_[scorerIdx]);
            scoreAccessors = TRY(labelScorers_[scorerIdx]->getScoreAccessors(scoringContexts_));
        }

        // Scores and timeframes of this label scorer, indexed like `scoringContexts_`. The spans
        // view into memory owned by `scoreAccessors`, so they share its scope.
        std::vector<std::optional<Nn::ScoreSpan>> scoreSpans;
        std::vector<Nn::TimeframeIndex>           scoreTimes;

        // Read the scores out of the accessors and apply them to the extension candidates; for
        // the first scorer this also creates them. Lazily computing scorers do their work here.
        {
            Core::StopWatch::Scope readoutTimer(scoreReadoutTimes_[scorerIdx]);
            readOutScoreAccessors(scoreAccessors, scoreSpans, scoreTimes);
            if (scorerIdx == 0ul) {
                createExtensions(scoreAccessors, scoreSpans, scoreTimes);
            }
            else {
                updateExtensionScores(scorerIdx, scoreAccessors, scoreSpans, scoreTimes);
            }
        }

        if (std::find(hypIsUnscorable_.begin(), hypIsUnscorable_.end(), true) != hypIsUnscorable_.end()) {
            if (expectMoreFeatures_) {
                // Continuing with the other hypotheses would make the result depend on when the input arrives
                return false;
            }
            std::erase_if(extensions_, [this](auto const& ext) { return hypIsUnscorable_[ext.baseHypIndex]; });
        }

        if (scorerIdx == 0ul) {
            // Counted only now, so that a step which can't be scored yet leaves no trace in the
            // statistics and doesn't claim a step number
            openStepStatistics();
            numInputHyps_ += beam_.size();
            numExtensionsAfterPrePruning_ += extensions_.size();
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlFull("num-input-hyps", beam_.size());
                stepwiseStatisticsChannel_ << Core::XmlFull("num-extensions-after-pre-pruning", extensions_.size());
            }
        }

        /*
         * Prune set of possible extensions by max beam size and possibly also by score, then
         * prepare the scoring contexts for the next scorer.
         */
        Core::StopWatch::Scope pruningTimer(intermediatePruningTimes_[scorerIdx]);
        scorePruning(extensions_, scoreThresholds_[scorerIdx], isLastScorer ? extensions_.size() : maxBeamSizes_[scorerIdx]);
        numHypsAfterIntermediatePruning_[scorerIdx] += extensions_.size();
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-intermediate-pruning", extensions_.size()) + Core::XmlAttribute("scorer", scorerIdx + 1);
        }
        if (extensions_.empty()) {
            break;
        }

        if (not isLastScorer) {
            prepareNextScoringContexts(scorerIdx);
        }
    }

    return true;
}

void LexiconfreeRNNTAlignsyncBeamSearch::readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const {
    scoreSpans.assign(scoreAccessors.size(), std::nullopt);
    scoreTimes.assign(scoreAccessors.size(), 0);

    for (size_t accessorIdx = 0ul; accessorIdx < scoreAccessors.size(); ++accessorIdx) {
        if (scoreAccessors[accessorIdx]) {
            scoreSpans[accessorIdx] = (*scoreAccessors[accessorIdx])->getScores();
            scoreTimes[accessorIdx] = (*scoreAccessors[accessorIdx])->getTime();
        }
    }
}

template<typename Visitor>
void LexiconfreeRNNTAlignsyncBeamSearch::forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, LabelHypothesis const& hyp, Visitor&& visit) {
    if (hyp.numLabelsSinceBlank >= maxLabelsPerFrame_) {
        visit(blankLabelIndex_, std::nullopt);
        return;
    }

    auto numTokens = allTokens_.size();

    if (not scoreSpan) {
        // No view: every token is a candidate, scored via `getScore`
        for (auto tokenIdx : allTokens_) {
            if (tokenIdx != sentenceEndLabelIndex_) {
                visit(tokenIdx, std::nullopt);
            }
        }
        return;
    }

    // The labels the view covers (sentence-end is only used at the segment end)
    if (maxExtensionsPerHyp_ == Core::Type<size_t>::max) {
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx < numTokens and tokenIdx != sentenceEndLabelIndex_) {
                visit(tokenIdx, std::optional<Score>(score));
            }
        });
    }
    else {
        // Limit them to the `maxExtensionsPerHyp_` best. Blank is kept in addition, because it can't be ranked against
        // labels by score if length normalization is used. The score is only part of the extension score if the
        // transition is scored. Otherwise, the token can't be ranked and is always kept because dropping it would
        // change the results.
        auto& heap = tokenSelectionHeap_;
        heap.clear();
        selectedTokens_.clear();
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx >= numTokens or tokenIdx == sentenceEndLabelIndex_) {
                return;
            }
            if (tokenIdx == blankLabelIndex_ or not labelScorers_.front()->scoresTransition(inferTransitionType(hyp.currentToken, tokenIdx))) {
                selectedTokens_.push_back(tokenIdx);
                return;
            }
            if (heap.size() < maxExtensionsPerHyp_) {
                heap.emplace_back(score, tokenIdx);
                std::push_heap(heap.begin(), heap.end());
            }
            else if (score < heap.front().first) {
                // Labels are visited in ascending order, so an equal score never beats the worst selected label
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = {score, tokenIdx};
                std::push_heap(heap.begin(), heap.end());
            }
        });
        for (auto const& entry : heap) {
            selectedTokens_.push_back(entry.second);
        }
        // Keep lexicon order
        std::sort(selectedTokens_.begin(), selectedTokens_.end());
        for (auto tokenIdx : selectedTokens_) {
            visit(tokenIdx, std::nullopt);
        }
    }

    // Blank is a candidate even if the view doesn't cover it
    if (not scoreSpan->score(blankLabelIndex_)) {
        visit(blankLabelIndex_, std::nullopt);
    }
}

void LexiconfreeRNNTAlignsyncBeamSearch::createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    // Assume the output labels are stored as lexicon lemma orth and ordered consistently with NN output index
    auto        lemmas           = lexicon_->lemmas();
    auto const& labelScorer      = labelScorers_.front();
    Score       currentBestScore = Core::Type<Score>::max;

    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto const& hyp           = beam_[hypIndex];
        auto        contextIndex  = hypIndexToContextIndexMap_[hypIndex];
        auto const& scoreAccessor = scoreAccessors[contextIndex];
        if (not scoreAccessor) {
            hypIsUnscorable_[hypIndex] = true;
            continue;
        }
        auto const& scoreSpan = scoreSpans[contextIndex];
        auto        scoreTime = scoreTimes[contextIndex];

        // Create the extension of `hyp` with `tokenIdx`, pre-pruned by score. `score`: the score of the first label
        // scorer if already known, otherwise it is looked up
        auto addExtension = [&](Nn::LabelIndex tokenIdx, std::optional<Score> score) {
            auto const* lemma          = lemmas.first[tokenIdx];
            auto        transitionType = inferTransitionType(hyp.currentToken, tokenIdx);
            auto        extScore       = hyp.score;
            auto        extTime        = Nn::TimeframeIndex(0);
            if (labelScorer->scoresTransition(transitionType)) {
                extScore += score ? *score : Nn::lookupScore(scoreSpan, *scoreAccessor, transitionType, tokenIdx);
                extTime = scoreTime;
            }

            // Impossible extension, e.g. a label emitted by a transition that a sparse view doesn't cover
            if (extScore >= Core::Type<Score>::max) {
                return;
            }

            // Pre-prune based on score before creating extension instance and appending to list
            if (scoreThresholds_.front() != Core::Type<Score>::max and extScore > currentBestScore + scoreThresholds_.front()) {
                return;
            }
            currentBestScore = std::min(currentBestScore, extScore);

            extensions_.push_back(
                    {.nextToken      = tokenIdx,
                     .pron           = lemma->pronunciations().first,
                     .score          = extScore,
                     .timeframe      = extTime,
                     .transitionType = transitionType,
                     .baseHypIndex   = hypIndex});
        };

        forEachCandidate(scoreSpan, hyp, addExtension);
    }
}

void LexiconfreeRNNTAlignsyncBeamSearch::updateExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    auto const& labelScorer = labelScorers_[scorerIdx];

    for (auto& ext : extensions_) {
        if (not labelScorer->scoresTransition(ext.transitionType)) {
            continue;
        }
        auto        contextIndex  = hypIndexToContextIndexMap_[ext.baseHypIndex];
        auto const& scoreAccessor = scoreAccessors[contextIndex];
        if (not scoreAccessor) {
            hypIsUnscorable_[ext.baseHypIndex] = true;
            continue;
        }

        auto const& scoreSpan = scoreSpans[contextIndex];
        ext.score += Nn::lookupScore(scoreSpan, *scoreAccessor, ext.transitionType, ext.nextToken);
        ext.timeframe = std::max(ext.timeframe, scoreTimes[contextIndex]);
    }
}

void LexiconfreeRNNTAlignsyncBeamSearch::prepareNextScoringContexts(size_t scorerIdx) {
    // Some scoring contexts from the current scorer may not have survived pruning, so the list is
    // rebuilt. Use -1 as placeholder to signify that this hyp was not visited yet.
    scoringContexts_.clear();
    hypIndexToContextIndexMap_.assign(beam_.size(), -1);
    for (auto const& ext : extensions_) {
        if (hypIndexToContextIndexMap_[ext.baseHypIndex] == -1) {
            hypIndexToContextIndexMap_[ext.baseHypIndex] = scoringContexts_.size();
            scoringContexts_.push_back(beam_[ext.baseHypIndex].scoringContexts[scorerIdx + 1]);
        }
    }
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::buildNewBeamFromExtensions() {
    newBeam_.clear();
    for (auto const& extension : extensions_) {
        auto const& baseHyp = beam_[extension.baseHypIndex];

        std::vector<Nn::ScoringContextRef> newScoringContexts;
        newScoringContexts.reserve(labelScorers_.size());
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            newScoringContexts.push_back(TRY(labelScorers_[scorerIdx]->extendedScoringContext(baseHyp.scoringContexts[scorerIdx], extension.nextToken, extension.transitionType)));
        }

        newBeam_.push_back({baseHyp, extension, newScoringContexts, lengthNormScale_});

        if (recombinationMode_ == RecombinationModeSum and extension.nextToken != blankLabelIndex_) {
            auto& hyp = newBeam_.back();
            hyp.outputTokens.push_back(extension.nextToken);
            hyp.outputTokensHash = Core::combineHashes(hyp.outputTokensHash, std::hash<Nn::LabelIndex>()(extension.nextToken));
        }
    }
    return Core::Status();
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::terminateHypotheses() {
    if (not useSentenceEnd_) {
        for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
            if (hypIsUnscorable_[hypIndex]) {
                terminatedHyps_.push_back(beam_[hypIndex]);
            }
        }
        return Core::Status();
    }

    extensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        if (hypIsUnscorable_[hypIndex]) {
            extensions_.push_back(
                    {.nextToken      = sentenceEndLabelIndex_,
                     .pron           = lexicon_->lemmas().first[sentenceEndLabelIndex_]->pronunciations().first,
                     .score          = beam_[hypIndex].score,
                     .timeframe      = 0,
                     .transitionType = Nn::TransitionType::SENTENCE_END,
                     .baseHypIndex   = hypIndex});
        }
    }

    for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
        if (not labelScorers_[scorerIdx]->scoresTransition(Nn::TransitionType::SENTENCE_END)) {
            continue;
        }

        scoringContexts_.clear();
        for (auto const& ext : extensions_) {
            scoringContexts_.push_back(beam_[ext.baseHypIndex].scoringContexts[scorerIdx]);
        }
        auto scoreAccessors = TRY(labelScorers_[scorerIdx]->getScoreAccessors(scoringContexts_));

        for (size_t extensionIdx = 0ul; extensionIdx < extensions_.size(); ++extensionIdx) {
            auto const& scoreAccessor = scoreAccessors[extensionIdx];
            if (not scoreAccessor) {
                // Acoustic label scorers have no frame left to score the sentence end at
                continue;
            }
            auto& ext = extensions_[extensionIdx];
            ext.score += (*scoreAccessor)->getScore(ext.transitionType, ext.nextToken);
            ext.timeframe = std::max(ext.timeframe, (*scoreAccessor)->getTime());
        }
    }

    for (auto const& ext : extensions_) {
        auto const& baseHyp = beam_[ext.baseHypIndex];
        if (isInfinite(ext.score)) {
            impossibleEndHyps_.push_back(baseHyp);
            continue;
        }
        // The scoring context is not updated as no further scoring is done afterwards
        terminatedHyps_.push_back({baseHyp, ext, baseHyp.scoringContexts, lengthNormScale_});
    }
    return Core::Status();
}

void LexiconfreeRNNTAlignsyncBeamSearch::applySentenceEndFallback() {
    if (not terminatedHyps_.empty()) {
        return;
    }

    warning() << "No hypothesis could be terminated by the end of the segment";

    // Prefer hypotheses that have at least consumed all frames
    if (not impossibleEndHyps_.empty()) {
        beam_.clear();
        terminatedHyps_.swap(impossibleEndHyps_);
    }
    if (sentenceEndFallback_) {
        log() << "Use sentence-end fallback";
        return;
    }

    LabelHypothesis emptyHypothesis;
    emptyHypothesis.trace = Core::ref(new LatticeTrace(emptyHypothesis.trace, nullptr, getBestHypothesis().trace->time, {0, 0}, {}));
    beam_.clear();
    terminatedHyps_.assign(1ul, emptyHypothesis);
}

template<typename Element>
void LexiconfreeRNNTAlignsyncBeamSearch::scorePruning(std::vector<Element>& elements, Score relativeThreshold, size_t maxBeamSize, std::optional<Score> referenceScore) {
    std::erase_if(elements, [](auto const& element) { return isInfinite(element.score); });

    if (elements.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and elements.size() > maxBeamSize) {
        // Plain max beam size pruning: keep exactly the maxBeamSize best elements
        std::nth_element(elements.begin(), elements.begin() + maxBeamSize, elements.end(), [](auto const& a, auto const& b) { return a.pruningScore() < b.pruningScore(); });
        elements.erase(elements.begin() + maxBeamSize, elements.end());
    }

    if (elements.size() <= maxBeamSize and relativeThreshold == Core::Type<Score>::max) {
        // Neither relative score pruning nor max beam size pruning triggers
        return;
    }

    // Find ranges for score histogram and setting absolute threshold
    Score lowerScore = Core::Type<Score>::max;
    Score upperScore = Core::Type<Score>::min;
    for (auto const& element : elements) {
        lowerScore = std::min(lowerScore, element.pruningScore());
        upperScore = std::max(upperScore, element.pruningScore());
    }

    Score absoluteThreshold = upperScore;

    // Pruning by relative score threshold
    if (relativeThreshold != Core::Type<Score>::max) {
        absoluteThreshold = referenceScore.value_or(lowerScore) + relativeThreshold;
    }

    // Pruning by max beam size
    if (elements.size() > maxBeamSize) {
        if (lowerScore == upperScore) {
            // A score threshold can't separate equal scores
            elements.erase(elements.begin() + maxBeamSize, elements.end());
        }
        else {
            scoreHistogram_.clear();
            scoreHistogram_.setLimits(lowerScore, upperScore);
            for (auto const& element : elements) {
                scoreHistogram_ += element.pruningScore();
            }
            absoluteThreshold = std::min(absoluteThreshold, scoreHistogram_.quantile(maxBeamSize));
        }
    }

    if (absoluteThreshold >= upperScore) {
        // Nothing will be pruned
        return;
    }

    std::erase_if(elements, [absoluteThreshold](auto const& element) { return element.pruningScore() > absoluteThreshold; });
}

void LexiconfreeRNNTAlignsyncBeamSearch::pruneHypotheses() {
    size_t const finalScorerIdx = labelScorers_.size() - 1;
    auto const   maxBeamSize    = maxBeamSizes_[finalScorerIdx];

    // Convert the score-threshold to an equivalent gap of length-normalized scores using the length of the reference
    auto relativeThreshold = [this, finalScorerIdx](LabelHypothesis const& reference) {
        auto threshold = scoreThresholds_[finalScorerIdx];
        return threshold == Core::Type<Score>::max ? threshold : static_cast<Score>(threshold / std::pow(reference.length, lengthNormScale_));
    };

    auto bestTerminated = std::min_element(terminatedHyps_.begin(), terminatedHyps_.end());
    auto bestActive     = std::min_element(newBeam_.begin(), newBeam_.end());

    if (bestActive != newBeam_.end()) {
        auto const& best = bestTerminated != terminatedHyps_.end() and *bestTerminated < *bestActive ? *bestTerminated : *bestActive;
        scorePruning(newBeam_, relativeThreshold(best), maxBeamSize, best.pruningScore());
    }

    if (bestTerminated != terminatedHyps_.end()) {
        scorePruning(terminatedHyps_, relativeThreshold(*bestTerminated), maxBeamSize);
    }

    scorePruning(impossibleEndHyps_, Core::Type<Score>::max, maxBeamSize);
}

void LexiconfreeRNNTAlignsyncBeamSearch::recombination(std::vector<LabelHypothesis>& hypotheses) {
    if (recombinationMode_ == RecombinationModeOff) {
        return;
    }

    // Hypotheses are recombined if they have the same scoring contexts, output tokens and number of labels since the last
    // blank. The output tokens are only tracked in sum mode, since summing probabilities is only valid for the same output
    // label sequence. Points at a hyp to avoid copies.
    struct RecombinationContext {
        LabelHypothesis const* hyp;

        bool operator==(RecombinationContext const& other) const {
            return hyp->numLabelsSinceBlank == other.hyp->numLabelsSinceBlank and
                   hyp->outputTokensHash == other.hyp->outputTokensHash and
                   hyp->outputTokens == other.hyp->outputTokens and
                   std::equal(hyp->scoringContexts.begin(), hyp->scoringContexts.end(),
                              other.hyp->scoringContexts.begin(), other.hyp->scoringContexts.end(),
                              Nn::ScoringContextEq{});
        }
    };
    struct RecombinationContextHash {
        size_t operator()(RecombinationContext const& context) const {
            size_t hash = Core::combineHashes(context.hyp->outputTokensHash, context.hyp->numLabelsSinceBlank);
            for (auto const& scoringContext : context.hyp->scoringContexts) {
                hash = Core::combineHashes(hash, Nn::ScoringContextHash{}(scoringContext));
            }
            return hash;
        }
    };

    tempHypotheses_.clear();
    // Reserve capacity because future reallocations would break the raw pointers we are storing
    tempHypotheses_.reserve(hypotheses.size());
    // Map each unique RecombinationContext in `hypotheses` to its representative hyp
    std::unordered_map<RecombinationContext, LabelHypothesis*, RecombinationContextHash> seenContexts;

    for (auto& hyp : hypotheses) {
        auto it = seenContexts.find(RecombinationContext{&hyp});

        if (it == seenContexts.end()) {
            // First time seeing this context. The key must point at the final location of the hyp
            tempHypotheses_.push_back(std::move(hyp));
            auto* representative = &tempHypotheses_.back();
            seenContexts.emplace(RecombinationContext{representative}, representative);
            continue;
        }

        auto* representative = it->second;
        Score mergedScore    = scaledLogAdd(representative->score, hyp.score, 1.0f, 1.0f);

        // Keep the better hyp as representative
        if (hyp < *representative) {
            std::swap(*representative, hyp);
        }

        // Insert the sibling chain of the worse hyp after the trace of the better one. Terminated hypotheses without
        // sentence-end still have the siblings from their time as active hypotheses.
        auto lastSibling = hyp.trace;
        if (representative->trace->sibling) {
            while (lastSibling->sibling) {
                lastSibling = lastSibling->sibling;
            }
            lastSibling->sibling = representative->trace->sibling;
        }
        representative->trace->sibling = hyp.trace;

        if (recombinationMode_ == RecombinationModeSum) {
            representative->score        = mergedScore;
            representative->scaledScore  = mergedScore / std::pow(representative->length, lengthNormScale_);
            representative->trace->score = {mergedScore, 0};
        }
    }

    hypotheses.swap(tempHypotheses_);
}

void LexiconfreeRNNTAlignsyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void LexiconfreeRNNTAlignsyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void LexiconfreeRNNTAlignsyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void LexiconfreeRNNTAlignsyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status LexiconfreeRNNTAlignsyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

void LexiconfreeRNNTAlignsyncBeamSearch::logStepStatistics() {
    if (debugChannel_.isOpen()) {
        std::stringstream ss;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Active hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
        }
        for (size_t hypIdx = 0ul; hypIdx < terminatedHyps_.size(); ++hypIdx) {
            ss << "Terminated hypothesis " << hypIdx + 1ul << ":  " << terminatedHyps_[hypIdx].toString() << "\n";
        }
        ss << "\n";
        debugChannel_ << ss.str();
    }

    if (stepwiseStatisticsChannel_.isOpen()) {
        auto logBestAndWorst = [this](std::vector<LabelHypothesis> const& hypotheses, std::string const& name) {
            if (hypotheses.empty()) {
                return;
            }
            auto [best, worst] = std::minmax_element(hypotheses.begin(), hypotheses.end());
            stepwiseStatisticsChannel_ << Core::XmlFull("best-" + name + "-hyp-score", best->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("best-" + name + "-hyp-normalized-score", best->scaledScore);
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-" + name + "-hyp-score", worst->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-" + name + "-hyp-normalized-score", worst->scaledScore);
        };
        logBestAndWorst(terminatedHyps_, "terminated");
        logBestAndWorst(beam_, "active");
    }

    closeStepStatistics();
}

void LexiconfreeRNNTAlignsyncBeamSearch::maximumStableDelayPruning() {
    // The hypotheses are at different frames, so count up to the latest one
    size_t numFrames = 0ul;
    for (auto const* hypotheses : {&beam_, &terminatedHyps_}) {
        for (auto const& hyp : *hypotheses) {
            numFrames = std::max<size_t>(numFrames, hyp.trace->time);
        }
    }
    if (numFrames + 1 <= maximumStableDelay_) {
        return;
    }

    auto                cutoff     = numFrames + 1 - maximumStableDelay_;
    Bliss::Lemma const* blankLemma = lexicon_->lemmas().first[blankLabelIndex_];
    auto                isPause    = [blankLemma](Bliss::Lemma const* lemma) {
        return lemma == blankLemma;
    };

    std::vector<StableDelayPruning::Hypothesis> hyps;
    hyps.reserve(beam_.size() + terminatedHyps_.size());
    for (auto& hyp : beam_) {
        // A blank head trace is replaced by a copy with a later end time on the next blank loop
        bool traceIsOpen = hyp.currentToken == blankLabelIndex_;
        hyps.push_back({&hyp.trace, traceIsOpen, traceIsOpen ? blankLemma : nullptr, hyp.score});
    }
    for (auto& hyp : terminatedHyps_) {
        hyps.push_back({&hyp.trace, false, nullptr, hyp.score});
    }

    StableDelayPruning pruning(cutoff, isPause);
    std::vector<bool>  keep;
    if (not pruning.apply(hyps, keep)) {
        warning() << "Most recent label in best hypothesis is before cutoff point for maximum-stable-delay-pruning so the limit will be surpassed";
    }

    size_t keepIndex = 0ul;
    for (auto* hypotheses : {&beam_, &terminatedHyps_}) {
        tempHypotheses_.clear();
        for (auto const& hyp : *hypotheses) {
            if (keep[keepIndex++]) {
                tempHypotheses_.push_back(hyp);
            }
        }
        hypotheses->swap(tempHypotheses_);
    }
}

}  // namespace Search
