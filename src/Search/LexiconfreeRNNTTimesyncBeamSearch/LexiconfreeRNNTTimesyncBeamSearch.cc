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

#include "LexiconfreeRNNTTimesyncBeamSearch.hh"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>

#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Lattice/LatticeAdaptor.hh>
#include <Math/Utilities.hh>
#include <Search/Helpers.hh>
#include <Search/StableDelayPruning.hh>
#include <Search/TracebackHelper.hh>
#include <Search/Types.hh>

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

LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          length(1),
          score(0.0),
          scaledScore(0.0),
          outputTokens(),
          outputTokensHash(0ul),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {}))) {}

LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis const&    base,
        LexiconfreeRNNTTimesyncBeamSearch::ExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                    newScoringContexts,
        float                                                        lengthNormScale)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          length(base.length),
          score(extension.score),
          scaledScore(),
          outputTokens(base.outputTokens),
          outputTokensHash(base.outputTokensHash),
          trace() {
    // If a non-blank label was predicted, increment length, append the label to the predicted labels
    // and fold it into the running hash of them
    switch (extension.transitionType) {
        case Nn::INITIAL_LABEL:
        case Nn::LABEL_TO_LABEL:
        case Nn::BLANK_TO_LABEL:
            length += 1;
            outputTokens.push_back(currentToken);
            outputTokensHash = Core::combineHashes(outputTokensHash, std::hash<Nn::LabelIndex>()(currentToken));
            break;
        default:
            break;
    }
    scaledScore = score / std::pow(length, lengthNormScale);

    // A blank loop extends the current blank item instead of appending a new one
    auto predecessor = extension.transitionType == Nn::TransitionType::BLANK_LOOP ? base.trace->predecessor : base.trace;

    // Only blank consumes the frame, labels are emitted within it
    auto timeframe = extension.timeframe;
    switch (extension.transitionType) {
        case Nn::TransitionType::INITIAL_BLANK:
        case Nn::TransitionType::LABEL_TO_BLANK:
        case Nn::TransitionType::BLANK_LOOP:
            timeframe += 1;
            break;
        default:
            break;
    }
    trace = Core::ref(new LatticeTrace(
            predecessor,
            extension.pron,
            timeframe,
            {score, 0},
            {}));
}

std::string LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis::toString() const {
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
 * =========================================
 * === LexiconfreeRNNTTimesyncBeamSearch ===
 * =========================================
 */

const Core::ParameterIntVector LexiconfreeRNNTTimesyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of elements in the search beam. Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterFloatVector LexiconfreeRNNTTimesyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune any hypotheses with a score that is at least this much worse than the best hypothesis. Pruning is applied after each intermediate label scorer.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool LexiconfreeRNNTTimesyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterFloat LexiconfreeRNNTTimesyncBeamSearch::paramLengthNormScale(
        "length-norm-scale",
        "Exponent of length for the hypothesis length normalization. Scaled scores are computed as score / length^length_norm_scale.",
        0.0);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramMaxLabelsPerFrame(
        "max-labels-per-timeframe",
        "Maximum number of non-blank label predictions per hypothesis in one timestep.",
        10, 0);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramBlankLabelIndex(
        "blank-label-index",
        "Index of the blank label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='blank'`.",
        Nn::invalidLabelIndex);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramSentenceEndLabelIndex(
        "sentence-end-label-index",
        "Index of the sentence end label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='sentence-end'` or `special='sentence-boundary'`. If not set, the search will not use sentence end.",
        Nn::invalidLabelIndex);

const Core::ParameterBool LexiconfreeRNNTTimesyncBeamSearch::paramSentenceEndFallBack(
        "sentence-end-fall-back",
        "Keep the beam as-is instead of producing an empty hypothesis if sentence-end has an infinite score for all hypotheses at the end of a segment.",
        true);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramMaximumStableDelay(
        "maximum-stable-delay",
        "Introduce a cutoff point at `current-time` - `delay`. Every hypothesis that disagrees with the current best anywhere before the cutoff gets pruned."
        "This way words in the traceback become stable after at most `delay` frames.",
        Core::Type<int>::max,
        0);

const Core::ParameterInt LexiconfreeRNNTTimesyncBeamSearch::paramMaximumStableDelayPruningInterval(
        "maximum-stable-delay-pruning-interval",
        "Interval of search steps after which the maximum-stable-delay-pruning gets applied.",
        10,
        1);

const Core::Choice LexiconfreeRNNTTimesyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "sum", RecombinationModeSum,
        "viterbi", RecombinationModeViterbi,
        Core::Choice::endMark());

const Core::ParameterChoice LexiconfreeRNNTTimesyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined and how: by summing "
        "their probabilities via log-sum-exp (sum) or by keeping only the better-scoring one (Viterbi).",
        RecombinationModeSum);

LexiconfreeRNNTTimesyncBeamSearch::LexiconfreeRNNTTimesyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          scoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          lengthNormScale_(paramLengthNormScale(config)),
          maxLabelsPerFrame_(paramMaxLabelsPerFrame(config)),
          blankLabelIndex_(paramBlankLabelIndex(config)),
          blankLemma_(),
          sentenceEndLemma_(),
          sentenceEndLabelIndex_(paramSentenceEndLabelIndex(config)),
          sentenceEndFallback_(paramSentenceEndFallBack(config)),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
          maximumStableDelay_(paramMaximumStableDelay(config)),
          maximumStableDelayPruningInterval_(paramMaximumStableDelayPruningInterval(config)),
          recombinationMode_(paramRecombinationMode(config)),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          debugChannel_(config, "debug"),
          labelScorers_(),
          beam_(),
          innerHyps_(),
          outerHyps_(),
          hypIndexToContextIndexMap_(),
          extensions_(),
          newBeam_(),
          scoringContexts_(),
          tempHypotheses_(),
          initializationTime_(),
          featureProcessingTime_(),
          numInputHyps_("num-input-hyps"),
          numOuterHyps_("num-outer-hyps"),
          numInnerHyps_("num-inner-hyps"),
          numInnerAndOuterHyps_("num-inner-and-outer-hyps"),
          numHypsAfterPruning_("num-hyps-after-pruning"),
          numActiveHyps_("num-active-hyps"),
          currentSearchStep_(0ul),
          finishedSegment_(false),
          searchStepsOpen_(false) {
    auto maxBeamSizes = paramMaxBeamSizes(config);
    maxBeamSizes_.insert(maxBeamSizes_.begin(), maxBeamSizes.begin(), maxBeamSizes.end());

    auto scoreThresholds = paramScoreThresholds(config);
    scoreThresholds_.insert(scoreThresholds_.begin(), scoreThresholds.begin(), scoreThresholds.end());
    // Fill up with default value
    for (size_t i = scoreThresholds_.size(); i < maxBeamSizes_.size(); ++i) {
        scoreThresholds_.push_back(Core::Type<Score>::max);
    }

    for (size_t i = 0ul; i < scoreThresholds_.size(); ++i) {
        useScorePruning_.push_back(scoreThresholds_[i] != Core::Type<Score>::max);
    }

    if (blankLabelIndex_ != Nn::invalidLabelIndex) {
        log() << "Use blank label with index " << blankLabelIndex_;
    }

    useSentenceEnd_ = sentenceEndLabelIndex_ != Nn::invalidLabelIndex;
    if (useSentenceEnd_) {
        log() << "Use sentence end label with index " << sentenceEndLabelIndex_;
    }
}

Speech::ModelCombination::Mode LexiconfreeRNNTTimesyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon;
}

bool LexiconfreeRNNTTimesyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_      = modelCombination.lexicon();
    labelScorers_ = modelCombination.labelScorers();

    if (labelScorers_.size() > maxBeamSizes_.size()) {
        error() << "Number of label scorers (" << labelScorers_.size() << ") exceeds number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }
    if (labelScorers_.size() < maxBeamSizes_.size()) {
        warning() << "Number of label scorers (" << labelScorers_.size() << ") is less than number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }

    // Per-scorer timers and statistics are indexed by label scorer. All statistics entries
    // share one name; the scorer is written as an attribute.
    numHypsAfterIntermediatePruning_.resize(labelScorers_.size(), Core::Statistics<u32>("num-hyps-after-intermediate-pruning"));
    scoreAndPruneExtensionsTimes_.resize(labelScorers_.size());
    scoringTimes_.resize(labelScorers_.size());
    scoreReadoutTimes_.resize(labelScorers_.size());
    intermediatePruningTimes_.resize(labelScorers_.size());

    auto blankLemma = lexicon_->specialLemma("blank");
    if (blankLemma) {
        if (blankLabelIndex_ == Nn::invalidLabelIndex) {
            blankLabelIndex_ = blankLemma->id();
            log() << "Use blank index " << blankLabelIndex_ << " inferred from lexicon";
        }
        else if (blankLabelIndex_ != static_cast<Nn::LabelIndex>(blankLemma->id())) {
            warning() << "Blank lemma exists in lexicon with id " << blankLemma->id() << " but is overwritten by config parameter with value " << blankLabelIndex_;
        }
    }
    if (blankLabelIndex_ == Nn::invalidLabelIndex) {
        error() << "Blank label index is not defined and cannot be inferred from the lexicon";
    }

    // Retrieve blankLemma_ from the lexicon through its label index
    auto lemmas = lexicon_->lemmas();
    for (auto lemmaIt = lemmas.first; lemmaIt != lemmas.second; ++lemmaIt) {
        if (static_cast<Nn::LabelIndex>((*lemmaIt)->id()) == blankLabelIndex_) {
            blankLemma_ = *lemmaIt;
            break;
        }
    }
    if (not blankLemma_) {
        warning() << "Blank label index " << blankLabelIndex_ << " has no lemma in the lexicon, so maximum-stable-delay pruning can't treat blank as pause";
    }

    sentenceEndLemma_ = lexicon_->specialLemma("sentence-end");
    if (!sentenceEndLemma_) {
        sentenceEndLemma_ = lexicon_->specialLemma("sentence-boundary");
    }
    if (sentenceEndLemma_) {
        if (sentenceEndLabelIndex_ == Nn::invalidLabelIndex) {
            sentenceEndLabelIndex_ = sentenceEndLemma_->id();
            useSentenceEnd_        = true;
            log() << "Use sentence-end index " << sentenceEndLabelIndex_ << " inferred from lexicon";
        }
        else if (sentenceEndLabelIndex_ != static_cast<Nn::LabelIndex>(sentenceEndLemma_->id())) {
            warning() << "SentenceEnd lemma exists in lexicon with id " << sentenceEndLemma_->id() << " but is overwritten by config parameter with value " << sentenceEndLabelIndex_;
        }
    }
    if (useSentenceEnd_ and (not sentenceEndLemma_ or static_cast<Nn::LabelIndex>(sentenceEndLemma_->id()) != sentenceEndLabelIndex_)) {
        // Retrieve sentenceEndLemma_ from the lexicon through its label index
        sentenceEndLemma_ = nullptr;
        for (auto lemmaIt = lemmas.first; lemmaIt != lemmas.second; ++lemmaIt) {
            if (static_cast<Nn::LabelIndex>((*lemmaIt)->id()) == sentenceEndLabelIndex_) {
                sentenceEndLemma_ = *lemmaIt;
                break;
            }
        }
        if (not sentenceEndLemma_) {
            warning() << "Sentence-end label index " << sentenceEndLabelIndex_ << " has no lemma in the lexicon";
        }
    }

    return true;
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
    // A previous segment that failed or was never finished may have left its element open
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
    recombinationTime_.reset();
    beamPruningTime_.reset();
    finalizeTime_.reset();
    for (auto& stat : numHypsAfterIntermediatePruning_) {
        stat.clear();
    }
    numInputHyps_.clear();
    numOuterHyps_.clear();
    numInnerHyps_.clear();
    numInnerAndOuterHyps_.clear();
    numHypsAfterPruning_.clear();
    numActiveHyps_.clear();

    initializationTime_.start();

    for (auto& labelScorer : labelScorers_) {
        labelScorer->reset();
    }

    commonPrefixCache_.reset();

    // Reset beam to a single empty hypothesis
    beam_.clear();
    beam_.push_back(LabelHypothesis());
    beam_.front().scoringContexts.clear();
    for (auto& labelScorer : labelScorers_) {
        auto initialContext = labelScorer->getInitialScoringContext();
        if (not initialContext) {
            initializationTime_.stop();
            return initialContext.error();
        }
        beam_.front().scoringContexts.push_back(*initialContext);
    }

    currentSearchStep_  = 0ul;
    stepStatisticsOpen_ = false;
    finishedSegment_    = false;

    initializationTime_.stop();

    openSearchSteps();
    return Core::Status();
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::finishSegment() {
    featureProcessingTime_.start();
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->signalNoMoreFeatures();
        if (not status.ok()) {
            featureProcessingTime_.stop();
            return closeSearchStepsOnError(status);
        }
    }
    featureProcessingTime_.stop();
    auto numSteps = decodeManySteps();
    if (not numSteps) {
        return closeSearchStepsOnError(numSteps.error());
    }
    finalizeTime_.start();
    auto status = finalizeHypotheses();
    finalizeTime_.stop();
    if (not status.ok()) {
        return closeSearchStepsOnError(status);
    }
    finishedSegment_ = true;
    closeSearchSteps();
    logStatistics();
    return Core::Status();
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::putFeature(Nn::DataView const& feature) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInput(feature);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInputs(features, nTimesteps);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Ref<const Traceback> LexiconfreeRNNTTimesyncBeamSearch::getCurrentBestTraceback() const {
    return getBestHypothesis().trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> LexiconfreeRNNTTimesyncBeamSearch::getCurrentBestWordLattice() const {
    auto&        bestHypothesis = getBestHypothesis();
    LatticeTrace endTrace(bestHypothesis.trace, 0, bestHypothesis.trace->time + 1, bestHypothesis.trace->score, {});

    for (auto const& hyp : beam_) {
        // The best hypothesis is already represented in endTrace
        if (&hyp == &bestHypothesis) {
            continue;
        }
        auto siblingTrace = Core::ref(new LatticeTrace(hyp.trace, 0, hyp.trace->time, hyp.trace->score, {}));
        endTrace.appendSiblingToChain(siblingTrace);
    }

    return endTrace.buildWordLattice(lexicon_);
}

Core::Ref<const LatticeTrace> LexiconfreeRNNTTimesyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getBestHypothesis().trace;
}

Core::Ref<const LatticeTrace> LexiconfreeRNNTTimesyncBeamSearch::getCommonPrefix() const {
    std::vector<Core::Ref<LatticeTrace>> traces(beam_.size());
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        traces[hypIndex] = beam_[hypIndex].trace;
    }

    auto prefix = commonPrefixCache_.commonPrefix(traces);
    if (not prefix) {
        warning("Common prefix of all traces is a sentinel value");
    }

    return prefix;
}

void LexiconfreeRNNTTimesyncBeamSearch::cutTracesBefore(Core::Ref<const LatticeTrace> const& trace) {
    if (not trace) {
        return;
    }
    std::vector<Core::Ref<LatticeTrace>> traces(beam_.size());
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        traces[hypIndex] = beam_[hypIndex].trace;
    }
    // The traces belong to the search, which only hands them out as const
    cutHistoryBefore(const_cast<LatticeTrace&>(*trace), traces);
}

Core::Expected<bool> LexiconfreeRNNTTimesyncBeamSearch::decodeStep() {
    if (finishedSegment_) {
        return false;
    }

    // Without hypotheses there is nothing to score, so no input can be consumed and the step would never progress
    if (beam_.empty()) {
        return false;
    }

    recognitionTime_.start();

    // Discard the partial work of this timestep if a label scorer can't score it yet or failed. `beam_` stays intact,
    // so the timestep is redone from scratch once the label scorers have received more input
    auto postponeTimestep = [this](bool symbolStepStatisticsOpen, Core::Status status = Core::Status()) -> Core::Expected<bool> {
        if (symbolStepStatisticsOpen and stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlClose("symbol-step-stats");
        }
        outerHyps_.clear();
        closeStepStatistics();
        recognitionTime_.stop();
        if (not status.ok()) {
            return std::unexpected(closeSearchStepsOnError(std::move(status)));
        }
        return false;
    };

    // Start timestep with beam of previous timestep
    innerHyps_ = beam_;

    size_t symbolStep = 0;

    // Start inner loop of this timestep
    while (true) {
        // Early stopping if no inner hyps left
        // This happens if all inner hyps were worse than the worst outer hyp
        if (innerHyps_.empty()) {
            break;
        }

        /*
         * Get score accessors of the first label scorer for all inner hyps. These get reused below for
         * both the blank and the non-blank extension candidates, since both start from the same inner
         * hyps and the same first label scorer
         */
        scoringContexts_.clear();
        for (auto const& hyp : innerHyps_) {
            scoringContexts_.push_back(hyp.scoringContexts.front());
        }

        std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors;
        {
            Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_.front());
            Core::StopWatch::Scope scoringTimer(scoringTimes_.front());
            auto                   result = labelScorers_.front()->getScoreAccessors(scoringContexts_);
            if (not result) {
                return postponeTimestep(false, result.error());
            }
            scoreAccessors = std::move(*result);
        }

        // Check if any scoring context could be scored
        bool anyScored = std::any_of(scoreAccessors.begin(), scoreAccessors.end(),
                                     [](auto const& a) { return a.has_value(); });
        if (not anyScored) {
            return postponeTimestep(false);
        }

        if (symbolStep == 0ul) {
            // Counted only now, so that a step which can't be scored yet leaves no trace in the
            // statistics and doesn't claim a step number
            openStepStatistics();
            numInputHyps_ += innerHyps_.size();
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlFull("num-input-hyps", innerHyps_.size());
            }
        }
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlOpen("symbol-step-stats") + Core::XmlAttribute("step", symbolStep);
        }

        /*
         * Extend inner hyps with the blank label, so they become outer hyps
         */
        {
            Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_.front());
            Core::StopWatch::Scope readoutTimer(scoreReadoutTimes_.front());
            createBlankExtensions(scoreAccessors);
        }

        // Unlike the non-blank extensions below, the blank extensions are not pruned after the first label scorer
        // because there is only one blank candidate per inner hyp, so an intermediate cut isn't needed for performance here
        auto scored = scoreAndPruneWithRemainingLabelScorers(extensions_, innerHyps_, false);
        if (not scored or not *scored) {
            return postponeTimestep(true, scored ? Core::Status() : scored.error());
        }

        // Create new label hypotheses from extension candidates and add them to the set of all outer hyps of this timestep
        buildNewBeamTime_.start();
        auto status = buildHypsFromExtensions(outerHyps_);
        buildNewBeamTime_.stop();
        if (not status.ok()) {
            return postponeTimestep(true, status);
        }

        recombinationTime_.start();
        recombination(outerHyps_);
        recombinationTime_.stop();

        numOuterHyps_ += outerHyps_.size();
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-outer-hyps", outerHyps_.size());
        }

        // Finish this step if the maximum number of output symbols has been reached
        if (symbolStep >= maxLabelsPerFrame_) {
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlClose("symbol-step-stats");
            }
            break;
        }

        /*
         * Extend inner hyps with non-blank labels
         */
        {
            Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_.front());
            Core::StopWatch::Scope readoutTimer(scoreReadoutTimes_.front());
            createExtensions(scoreAccessors);
        }

        // Score/beam-size-prune extension candidates after the first label scorer
        {
            Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_.front());
            Core::StopWatch::Scope pruningTimer(intermediatePruningTimes_.front());
            size_t                 maxBeamSize = extensions_.size();
            if (labelScorers_.size() > 1ul) {
                maxBeamSize = maxBeamSizes_.front();
            }
            scorePruning(extensions_, scoreThresholds_.front(), maxBeamSize, [](auto const& ext) { return ext.score; });
        }
        numHypsAfterIntermediatePruning_.front() += extensions_.size();
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-intermediate-pruning", extensions_.size()) + Core::XmlAttribute("scorer", 1);
        }

        scored = scoreAndPruneWithRemainingLabelScorers(extensions_, innerHyps_, true);
        if (not scored or not *scored) {
            return postponeTimestep(true, scored ? Core::Status() : scored.error());
        }

        // Prune extension candidates down to maxBeamSize based on the raw score
        // Intentionally not length-normalized here, matching torchaudio's RNNTBeamSearch reference
        beamPruningTime_.start();
        scorePruning(extensions_, Core::Type<Score>::max, maxBeamSizes_[labelScorers_.size() - 1], [](auto const& ext) { return ext.score; });
        beamPruningTime_.stop();

        // Create new label hypotheses from extension candidates
        buildNewBeamTime_.start();
        newBeam_.clear();
        status = buildHypsFromExtensions(newBeam_);
        buildNewBeamTime_.stop();
        if (not status.ok()) {
            return postponeTimestep(true, status);
        }

        // If there are already more than maxBeamSize outer hyps,
        // remove all inner hyps with a score that is worse than the worst score of the max-beam-size best outer hyps
        beamPruningTime_.start();
        Score outerHypsThreshold = std::numeric_limits<Score>::infinity();
        if (outerHyps_.size() >= maxBeamSizes_[labelScorers_.size() - 1]) {
            auto kth = outerHyps_.begin() + (maxBeamSizes_[labelScorers_.size() - 1] - 1);
            std::nth_element(outerHyps_.begin(), kth, outerHyps_.end(),
                             [](auto const& a, auto const& b) { return a.score < b.score; });
            outerHypsThreshold = kth->score;

            innerHyps_.clear();
            for (auto& hyp : newBeam_) {
                if (hyp.score < outerHypsThreshold) {
                    innerHyps_.push_back(std::move(hyp));
                }
            }
        }
        else {
            innerHyps_.swap(newBeam_);
        }
        beamPruningTime_.stop();

        numInnerHyps_ += innerHyps_.size();
        numInnerAndOuterHyps_ += (innerHyps_.size() + outerHyps_.size());
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-inner-hyps", innerHyps_.size());
            stepwiseStatisticsChannel_ << Core::XmlFull("num-inner-and-outer-hyps", innerHyps_.size() + outerHyps_.size());
            stepwiseStatisticsChannel_ << Core::XmlClose("symbol-step-stats");
        }

        ++symbolStep;

    }  // end of inner loop

    // Prune all hyps of this timestep at the end of this timestep based on the length-normalized score
    beamPruningTime_.start();
    Score relativeThreshold = scoreThresholds_[labelScorers_.size() - 1];
    if (useScorePruning_[labelScorers_.size() - 1] and lengthNormScale_ != 0.0f and not outerHyps_.empty()) {
        // Convert score-threshold to an equivalent length-normalized-score gap using the current best hypothesis's length
        auto const& bestHyp = *std::min_element(outerHyps_.begin(), outerHyps_.end());
        relativeThreshold /= std::pow(bestHyp.length, lengthNormScale_);
    }
    scorePruning(outerHyps_, relativeThreshold, maxBeamSizes_[labelScorers_.size() - 1], [](auto const& hyp) { return hyp.scaledScore; });
    beamPruningTime_.stop();
    numHypsAfterPruning_ += outerHyps_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-pruning", outerHyps_.size()) + Core::XmlAttribute("scorer", labelScorers_.size());
    }

    // The leftover outer hyps of this timestep will be the inner hyps to start with in the next timestep
    beam_ = std::move(outerHyps_);
    outerHyps_.clear();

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
            stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-maximum-stable-delay-pruning", beam_.size());
        }
    }

    // Counted after all pruning of this step, including maximum-stable-delay pruning
    numActiveHyps_ += beam_.size();

    recognitionTime_.stop();

    logStepStatistics();
    return true;
}

LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis const& LexiconfreeRNNTTimesyncBeamSearch::getBestHypothesis() const {
    verify(not beam_.empty());

    return *std::min_element(beam_.begin(), beam_.end());
}

LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis const& LexiconfreeRNNTTimesyncBeamSearch::getWorstHypothesis() const {
    verify(not beam_.empty());

    return *std::max_element(beam_.begin(), beam_.end());
}

void LexiconfreeRNNTTimesyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }
}

void LexiconfreeRNNTTimesyncBeamSearch::logOwnStatistics() const {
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
    statisticsChannel_ << Core::XmlFull("recombination-time", recombinationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("beam-pruning-time", beamPruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("recognition-time");
    statisticsChannel_ << Core::XmlFull("finalize-time", finalizeTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("timing-statistics");
    statisticsChannel_ << Core::XmlOpen("search-statistics");
    numInputHyps_.write(statisticsChannel_);
    for (size_t i = 0ul; i < numHypsAfterIntermediatePruning_.size(); ++i) {
        numHypsAfterIntermediatePruning_[i].write(statisticsChannel_, {Core::XmlAttribute("scorer", i + 1)});
    }
    numOuterHyps_.write(statisticsChannel_);
    numInnerHyps_.write(statisticsChannel_);
    numInnerAndOuterHyps_.write(statisticsChannel_);
    numHypsAfterPruning_.write(statisticsChannel_);
    numActiveHyps_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Nn::TransitionType LexiconfreeRNNTTimesyncBeamSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const {
    bool prevIsBlank = prevLabel == blankLabelIndex_;
    bool nextIsBlank = nextLabel == blankLabelIndex_;

    if (prevLabel == Nn::invalidLabelIndex) {
        if (nextIsBlank) {
            return Nn::TransitionType::INITIAL_BLANK;
        }
        else {
            return Nn::TransitionType::INITIAL_LABEL;
        }
    }

    if (prevIsBlank) {
        if (nextIsBlank) {
            return Nn::TransitionType::BLANK_LOOP;
        }
        else {
            return Nn::TransitionType::BLANK_TO_LABEL;
        }
    }
    else {
        if (nextIsBlank) {
            return Nn::TransitionType::LABEL_TO_BLANK;
        }
        else {
            return Nn::TransitionType::LABEL_TO_LABEL;
        }
    }
}

void LexiconfreeRNNTTimesyncBeamSearch::createBlankExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors) {
    extensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < innerHyps_.size(); ++hypIndex) {
        auto& hyp = innerHyps_[hypIndex];

        auto const& scoreAccessor = scoreAccessors[hypIndex];
        if (not scoreAccessor) {
            continue;
        }

        auto  transitionType = inferTransitionType(hyp.currentToken, blankLabelIndex_);
        Score extScore       = hyp.score;
        if (labelScorers_.front()->scoresTransition(transitionType)) {
            extScore += (*scoreAccessor)->getScore(transitionType, blankLabelIndex_);
        }

        extensions_.push_back(
                {.nextToken      = blankLabelIndex_,
                 .pron           = blankLemma_ ? static_cast<Bliss::LemmaPronunciation const*>(blankLemma_->pronunciations().first) : nullptr,
                 .score          = extScore,
                 .timeframe      = (*scoreAccessor)->getTime(),
                 .transitionType = transitionType,
                 .baseHypIndex   = hypIndex});
    }
}

void LexiconfreeRNNTTimesyncBeamSearch::createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors) {
    // Assume the output labels are stored as lexicon lemma orth and ordered consistently with NN output index
    auto  lemmas           = lexicon_->lemmas();
    Score currentBestScore = Core::Type<Score>::max;

    extensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < innerHyps_.size(); ++hypIndex) {
        auto& hyp = innerHyps_[hypIndex];

        auto const& scoreAccessor = scoreAccessors[hypIndex];
        if (not scoreAccessor) {
            continue;
        }

        auto scoreSpan = (*scoreAccessor)->getScores();
        auto scoreTime = (*scoreAccessor)->getTime();

        // Iterate over possible successors (all lemmas)
        for (auto lemmaIt = lemmas.first; lemmaIt != lemmas.second; ++lemmaIt) {
            const Bliss::Lemma* lemma(*lemmaIt);
            Nn::LabelIndex      tokenIdx = lemma->id();

            // Blank turns an inner hyp into an outer hyp (handled above)
            // it can't extend an inner hyp into another inner hyp, so skip it here
            if (tokenIdx == blankLabelIndex_) {
                continue;
            }

            // Sentence-end is only scored at the end of the segment
            if (useSentenceEnd_ and tokenIdx == sentenceEndLabelIndex_) {
                continue;
            }

            auto  transitionType = inferTransitionType(hyp.currentToken, tokenIdx);
            Score extScore       = hyp.score;
            if (labelScorers_.front()->scoresTransition(transitionType)) {
                extScore += Nn::lookupScore(scoreSpan, *scoreAccessor, transitionType, tokenIdx);
            }

            // Pre-prune based on score before creating extension instance and appending to list
            if (useScorePruning_.front() and extScore > currentBestScore + scoreThresholds_.front()) {
                continue;
            }
            currentBestScore = std::min(currentBestScore, extScore);

            extensions_.push_back(
                    {.nextToken      = tokenIdx,
                     .pron           = lemma->pronunciations().first,
                     .score          = extScore,
                     .timeframe      = scoreTime,
                     .transitionType = transitionType,
                     .baseHypIndex   = hypIndex});
        }
    }
}

Core::Expected<bool> LexiconfreeRNNTTimesyncBeamSearch::scoreAndPruneWithRemainingLabelScorers(std::vector<ExtensionCandidate>& extensions, std::vector<LabelHypothesis> const& baseHyps, bool countStatistics) {
    for (size_t scorerIdx = 1ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
        Core::StopWatch::Scope scoreAndPruneTimer(scoreAndPruneExtensionsTimes_[scorerIdx]);
        auto const&            labelScorer = labelScorers_[scorerIdx];

        // Collect the scoring contexts of this scorer needed for the surviving extensions
        scoringContexts_.clear();
        hypIndexToContextIndexMap_.assign(baseHyps.size(), -1);
        for (auto const& ext : extensions) {
            if (hypIndexToContextIndexMap_[ext.baseHypIndex] == -1) {
                hypIndexToContextIndexMap_[ext.baseHypIndex] = scoringContexts_.size();
                scoringContexts_.push_back(baseHyps[ext.baseHypIndex].scoringContexts[scorerIdx]);
            }
        }

        std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors;
        {
            Core::StopWatch::Scope scoringTimer(scoringTimes_[scorerIdx]);
            scoreAccessors = TRY(labelScorer->getScoreAccessors(scoringContexts_));
        }

        // Without this check, all extensions would be pruned as unscorable below and the timestep would end
        // with an empty beam
        bool anyScored = std::any_of(scoreAccessors.begin(), scoreAccessors.end(),
                                     [](auto const& a) { return a.has_value(); });
        if (not scoringContexts_.empty() and not anyScored) {
            return false;
        }

        {
            Core::StopWatch::Scope readoutTimer(scoreReadoutTimes_[scorerIdx]);

            std::vector<std::optional<Nn::ScoreSpan>> scoreSpans(scoreAccessors.size(), std::nullopt);
            std::vector<Nn::TimeframeIndex>           scoreTimes(scoreAccessors.size(), 0);
            for (size_t accessorIdx = 0ul; accessorIdx < scoreAccessors.size(); ++accessorIdx) {
                if (scoreAccessors[accessorIdx]) {
                    scoreSpans[accessorIdx] = (*scoreAccessors[accessorIdx])->getScores();
                    scoreTimes[accessorIdx] = (*scoreAccessors[accessorIdx])->getTime();
                }
            }

            for (auto& ext : extensions) {
                if (not labelScorer->scoresTransition(ext.transitionType)) {
                    continue;
                }

                auto        contextIdx    = hypIndexToContextIndexMap_[ext.baseHypIndex];
                auto const& scoreAccessor = scoreAccessors[contextIdx];
                if (not scoreAccessor) {
                    // Extension is not scorable so set the score to max in order to prune it later
                    ext.score = Core::Type<Score>::max;
                    continue;
                }

                auto const& scoreSpan = scoreSpans[contextIdx];
                ext.score += Nn::lookupScore(scoreSpan, *scoreAccessor, ext.transitionType, ext.nextToken);
                ext.timeframe = std::max(ext.timeframe, scoreTimes[contextIdx]);
            }
        }

        Core::StopWatch::Scope pruningTimer(intermediatePruningTimes_[scorerIdx]);
        size_t                 maxBeamSize = extensions.size();
        if (scorerIdx < labelScorers_.size() - 1) {
            maxBeamSize = maxBeamSizes_[scorerIdx];
        }
        scorePruning(extensions, scoreThresholds_[scorerIdx], maxBeamSize, [](auto const& ext) { return ext.score; });
        if (countStatistics) {
            numHypsAfterIntermediatePruning_[scorerIdx] += extensions.size();
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-intermediate-pruning", extensions.size()) + Core::XmlAttribute("scorer", scorerIdx + 1);
            }
        }
    }
    return true;
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::buildHypsFromExtensions(std::vector<LabelHypothesis>& hyps) {
    for (auto const& extension : extensions_) {
        auto const& baseHyp = innerHyps_[extension.baseHypIndex];

        std::vector<Nn::ScoringContextRef> newScoringContexts;
        newScoringContexts.reserve(labelScorers_.size());
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            newScoringContexts.push_back(TRY(labelScorers_[scorerIdx]->extendedScoringContext(baseHyp.scoringContexts[scorerIdx], extension.nextToken, extension.transitionType)));
        }

        hyps.push_back({baseHyp, extension, newScoringContexts, lengthNormScale_});
    }
    return Core::Status();
}

template<typename Element, typename ScoreFn>
void LexiconfreeRNNTTimesyncBeamSearch::scorePruning(std::vector<Element>& elements, Score relativeThreshold, size_t maxBeamSize, ScoreFn scoreFn) {
    // Remove elements that could not be scored by some label scorer
    elements.erase(
            std::remove_if(
                    elements.begin(),
                    elements.end(),
                    [](auto const& elem) { return isInfinite(elem.score); }),
            elements.end());

    if (elements.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and elements.size() > maxBeamSize) {
        // Plain max beam size pruning: keep exactly the maxBeamSize best elements
        std::nth_element(elements.begin(), elements.begin() + maxBeamSize, elements.end(), [&scoreFn](auto const& a, auto const& b) { return scoreFn(a) < scoreFn(b); });
        elements.resize(maxBeamSize);
    }

    if (elements.size() <= maxBeamSize and relativeThreshold == Core::Type<Score>::max) {
        // Neither relative score pruning nor max beam size pruning triggers
        return;
    }

    Score lowerScore = Core::Type<Score>::max;
    Score upperScore = Core::Type<Score>::min;
    for (auto const& elem : elements) {
        lowerScore = std::min(lowerScore, scoreFn(elem));
        upperScore = std::max(upperScore, scoreFn(elem));
    }

    if (lowerScore == upperScore) {
        // All scores are the same (usually only happens when exactly 1 element is active)
        if (elements.size() > maxBeamSize) {
            elements.resize(maxBeamSize);
        }
        return;
    }

    Score absoluteThreshold = upperScore;

    // Prune by relative score threshold
    if (relativeThreshold != Core::Type<Score>::max) {
        absoluteThreshold = lowerScore + relativeThreshold;
    }

    // Prune by max beam size, approximated via a histogram (unless enable-histogram-pruning is false, see above)
    if (elements.size() > maxBeamSize) {
        scoreHistogram_.clear();
        scoreHistogram_.setLimits(lowerScore, upperScore);
        for (auto const& elem : elements) {
            scoreHistogram_ += scoreFn(elem);
        }
        absoluteThreshold = std::min(absoluteThreshold, scoreHistogram_.quantile(maxBeamSize));
    }

    if (absoluteThreshold >= upperScore) {
        // Nothing will be pruned
        return;
    }

    // Remove elements with scoreFn(elem) > absoluteThreshold
    elements.erase(
            std::remove_if(
                    elements.begin(),
                    elements.end(),
                    [&scoreFn, absoluteThreshold](auto const& elem) { return scoreFn(elem) > absoluteThreshold; }),
            elements.end());
}

void LexiconfreeRNNTTimesyncBeamSearch::recombination(std::vector<LexiconfreeRNNTTimesyncBeamSearch::LabelHypothesis>& hypotheses) {
    if (recombinationMode_ == RecombinationModeOff) {
        return;
    }

    // Unique combination of currentToken, scoringContexts and, in sum mode only, outputTokens, since summing
    // probabilities is only valid for the same output label sequence. Points at a hyp to avoid copying outputTokens.
    struct RecombinationContext {
        LabelHypothesis const* hyp;
        bool                   ignoreOutputTokens;

        bool operator==(RecombinationContext const& other) const {
            if (hyp->currentToken != other.hyp->currentToken) {
                return false;
            }
            if (not ignoreOutputTokens and (hyp->outputTokensHash != other.hyp->outputTokensHash or hyp->outputTokens != other.hyp->outputTokens)) {
                return false;
            }
            if (hyp->scoringContexts.size() != other.hyp->scoringContexts.size()) {
                return false;
            }
            for (size_t i = 0ul; i < hyp->scoringContexts.size(); ++i) {
                if (not Nn::ScoringContextEq{}(hyp->scoringContexts[i], other.hyp->scoringContexts[i])) {
                    return false;
                }
            }
            return true;
        }
    };
    struct RecombinationContextHash {
        size_t operator()(RecombinationContext const& context) const {
            size_t h1 = context.hyp->currentToken;
            size_t h2 = 0;
            for (auto const& scoringContext : context.hyp->scoringContexts) {
                h2 = Core::combineHashes(h2, Nn::ScoringContextHash{}(scoringContext));
            }
            size_t h3 = context.ignoreOutputTokens ? 0ul : context.hyp->outputTokensHash;
            return Core::combineHashes(Core::combineHashes(h1, h2), h3);
        }
    };

    bool ignoreOutputTokens = recombinationMode_ == RecombinationModeViterbi;

    tempHypotheses_.clear();
    tempHypotheses_.reserve(hypotheses.size());  // Reserve capacity because future reallocations would break the raw pointers
    // Map each unique RecombinationContext in `hypotheses` to its representative hyp
    std::unordered_map<RecombinationContext, LabelHypothesis*, RecombinationContextHash> seenScoringContexts;

    for (auto& hyp : hypotheses) {
        // Probe with a key pointing at `hyp` in its original location. That pointer is only dereferenced
        // for this lookup and never stored, since `hyp` may be moved-from right after.
        auto it = seenScoringContexts.find(RecombinationContext{&hyp, ignoreOutputTokens});

        if (it == seenScoringContexts.end()) {
            // First time seeing this context -> keep this hyp as representative.
            // Move it into the stable tempHypotheses_ storage first and key the map entry off of that
            // address, so the stored pointer stays valid even though `hyp` itself is now moved-from
            tempHypotheses_.push_back(std::move(hyp));
            LabelHypothesis* stableHyp = &tempHypotheses_.back();
            seenScoringContexts.emplace(RecombinationContext{stableHyp, ignoreOutputTokens}, stableHyp);
        }
        else {
            verify(not hyp.trace->sibling);

            auto* existingHyp = it->second;

            // In sum mode, merge scores in probability space (log-sum-exp of the two path scores)
            // In viterbi mode, no merging happens, the better hyp's own score is kept as-is
            bool  mergeScores = recombinationMode_ == RecombinationModeSum;
            Score mergedScore = mergeScores ? scaledLogAdd(existingHyp->score, hyp.score, 1.0f, 1.0f) : 0.0f;

            if (hyp.score < existingHyp->score) {
                // New hyp is better -> keep it as representative and add existing one as sibling
                hyp.trace->sibling = existingHyp->trace;
                *existingHyp       = std::move(hyp);  // Overwrite in-place
            }
            else {
                // New hyp is worse -> add it as sibling to the existing representative
                hyp.trace->sibling          = existingHyp->trace->sibling;
                existingHyp->trace->sibling = hyp.trace;
            }

            if (mergeScores) {
                // Recompute scaled score from the merged score
                existingHyp->score       = mergedScore;
                existingHyp->scaledScore = mergedScore / std::pow(existingHyp->length, lengthNormScale_);
            }
        }
    }

    hypotheses.swap(tempHypotheses_);
}

void LexiconfreeRNNTTimesyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void LexiconfreeRNNTTimesyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void LexiconfreeRNNTTimesyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void LexiconfreeRNNTTimesyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

void LexiconfreeRNNTTimesyncBeamSearch::logStepStatistics() {
    if (debugChannel_.isOpen()) {
        std::stringstream ss;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
        }
        ss << "\n";
        debugChannel_ << ss.str();
    }

    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("active-hyps", beam_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("best-hyp-score", getBestHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlFull("worst-hyp-score", getWorstHypothesis().score);
    }

    closeStepStatistics();
}

Core::Status LexiconfreeRNNTTimesyncBeamSearch::finalizeHypotheses() {
    if (not useSentenceEnd_) {
        return Core::Status();
    }

    // Create sentence-end extensions for all hypotheses in beam
    extensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto& hyp = beam_[hypIndex];
        extensions_.push_back(
                {.nextToken      = sentenceEndLabelIndex_,
                 .pron           = sentenceEndLemma_ ? static_cast<Bliss::LemmaPronunciation const*>(sentenceEndLemma_->pronunciations().first) : nullptr,
                 .score          = hyp.score,
                 .timeframe      = hyp.trace->time,  // Sentence-end doesn't consume a frame
                 .transitionType = Nn::TransitionType::SENTENCE_END,
                 .baseHypIndex   = hypIndex});
    }

    // Score sentence-end with all label scorers
    for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
        auto const& labelScorer = labelScorers_[scorerIdx];
        if (not labelScorer->scoresTransition(Nn::TransitionType::SENTENCE_END)) {
            continue;
        }

        scoringContexts_.clear();
        for (auto const& hyp : beam_) {
            scoringContexts_.push_back(hyp.scoringContexts[scorerIdx]);
        }
        auto scoreAccessors = TRY(labelScorer->getScoreAccessors(scoringContexts_));

        for (auto& ext : extensions_) {
            // Acoustic label scorers have no frame left to score the sentence-end at
            if (auto const& scoreAccessor = scoreAccessors[ext.baseHypIndex]) {
                ext.score += (*scoreAccessor)->getScore(ext.transitionType, ext.nextToken);
            }
        }
    }

    newBeam_.clear();
    for (auto const& ext : extensions_) {
        if (isInfinite(ext.score)) {
            continue;
        }
        auto const& baseHyp = beam_[ext.baseHypIndex];
        // The scoring contexts are not updated as no further scoring is done afterwards
        newBeam_.push_back({baseHyp, ext, baseHyp.scoringContexts, lengthNormScale_});
    }

    if (not newBeam_.empty()) {
        beam_.swap(newBeam_);
    }
    else if (not beam_.empty()) {
        warning("No hypothesis can be finished with sentence-end at the end of the segment.");
        if (sentenceEndFallback_) {
            log() << "Use sentence-end fallback";
            // Keep `beam_` as it is
        }
        else {
            newBeam_.push_back(LabelHypothesis());
            newBeam_.front().trace->time          = beam_.front().trace->time;  // Retrieve the timeframe from any hyp in the old beam
            newBeam_.front().trace->pronunciation = nullptr;
            newBeam_.front().trace->predecessor   = Core::ref(new LatticeTrace(0, {0, 0}, {}));
            beam_.swap(newBeam_);
        }
    }

    numActiveHyps_ += beam_.size();

    // Log statistics about the final beam
    if (debugChannel_.isOpen()) {
        std::stringstream ss;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
        }
        ss << "\n";
        debugChannel_ << ss.str();
    }

    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("final-beam-stats");
        stepwiseStatisticsChannel_ << Core::XmlFull("active-hyps", beam_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("best-hyp-score", getBestHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlFull("worst-hyp-score", getWorstHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlClose("final-beam-stats");
    }
    return Core::Status();
}

void LexiconfreeRNNTTimesyncBeamSearch::maximumStableDelayPruning() {
    if (currentSearchStep_ + 1 <= maximumStableDelay_) {
        return;
    }

    auto cutoff  = currentSearchStep_ + 1 - maximumStableDelay_;
    auto isPause = [this](Bliss::Lemma const* lemma) {
        return lemma and lemma == blankLemma_;
    };

    std::vector<StableDelayPruning::Hypothesis> hyps;
    hyps.reserve(beam_.size());
    for (auto& hyp : beam_) {
        // A blank head trace is replaced by a copy with a later end time on the next blank loop
        bool                traceIsOpen = hyp.currentToken == blankLabelIndex_;
        Bliss::Lemma const* lemma       = (traceIsOpen and hyp.trace->pronunciation) ? hyp.trace->pronunciation->lemma() : nullptr;
        hyps.push_back({&hyp.trace, traceIsOpen, isPause(lemma) ? lemma : nullptr, hyp.score});
    }

    StableDelayPruning pruning(cutoff, isPause);
    std::vector<bool>  keep;
    if (not pruning.apply(hyps, keep)) {
        warning() << "Most recent label in best hypothesis is before cutoff point for maximum-stable-delay-pruning so the limit will be surpassed";
    }

    tempHypotheses_.clear();
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        if (keep[hypIndex]) {
            tempHypotheses_.push_back(beam_[hypIndex]);
        }
    }
    beam_.swap(tempHypotheses_);
}

}  // namespace Search
