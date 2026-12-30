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

#include "LexiconfreeTimesyncBeamSearch.hh"

#include <algorithm>
#include <array>
#include <strings.h>

#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Lattice/LatticeAdaptor.hh>
#include <Math/Utilities.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/Histogram.hh>
#include <Search/StableDelayPruning.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>
#include <numeric>

namespace Search {

namespace {

enum RecombinationMode {
    RecombinationModeOff,
    RecombinationModeOn,
};

}  // namespace

/*
 * =======================
 * === LabelHypothesis ===
 * =======================
 */

LexiconfreeTimesyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          score(0.0),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {}))) {}

LexiconfreeTimesyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LexiconfreeTimesyncBeamSearch::LabelHypothesis const&    base,
        LexiconfreeTimesyncBeamSearch::ExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                newScoringContexts)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          score(extension.score),
          trace() {
    Core::Ref<LatticeTrace> predecessor;
    switch (extension.transitionType) {
        case Nn::TransitionType::LABEL_LOOP:
        case Nn::TransitionType::BLANK_LOOP:
        case Nn::TransitionType::SILENCE_LOOP:
        case Nn::TransitionType::NONWORD_LOOP:
            predecessor = base.trace->predecessor;
            break;
        default:
            predecessor = base.trace;
            break;
    }

    // A label ends after the frame it was scored at, sentence-end at that frame. Labels scored at the same frame
    // as the previous item (vertical transitions) end at the same time as it.
    auto frameEnd  = extension.transitionType == Nn::TransitionType::SENTENCE_END ? extension.timeframe : extension.timeframe + 1;
    auto timeframe = std::max(base.trace->time, frameEnd);
    trace          = Core::ref(new LatticeTrace(
            predecessor,
            extension.pron,
            timeframe,
            {score, 0},
            {}));
}

std::string LexiconfreeTimesyncBeamSearch::LabelHypothesis::toString() const {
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
 * =====================================
 * === LexiconfreeTimesyncBeamSearch ===
 * =====================================
 */

const Core::ParameterIntVector LexiconfreeTimesyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of elements in the search beam. Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterFloatVector LexiconfreeTimesyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune any hypotheses with a score that is at least this much worse than the best hypothesis. Pruning is applied after each intermediate label scorer.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool LexiconfreeTimesyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramBlankLabelIndex(
        "blank-label-index",
        "Index of the blank label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='blank'`. If not set, the search will not use blank.",
        Nn::invalidLabelIndex);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramSilenceLabelIndex(
        "silence-label-index",
        "Index of the silence label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='silence'`. If not set, the search will not use silence.",
        Nn::invalidLabelIndex);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramSentenceEndLabelIndex(
        "sentence-end-label-index",
        "Index of the sentence end label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='sentence-end'` or `special='sentence-boundary'`. If not set, the search will not use sentence end.",
        Nn::invalidLabelIndex);

const Core::ParameterBool LexiconfreeTimesyncBeamSearch::paramCollapseRepeatedLabels(
        "collapse-repeated-labels",
        "Collapse repeated emission of the same label into one output. If false, every emission is treated like a new output.",
        false);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramMaxExtensionsPerHyp(
        "max-extensions-per-hyp",
        "Maximum number of extensions per hypothesis, taking the best labels according to the first label scorer."
        " If not set, this defaults to the first max-beam-size unless the first score-threshold is set, in which case it is not limited."
        " With enable-histogram-pruning=false the default does not change the best hypotheses; with histogram pruning"
        " the kept set can shift slightly. With a single label scorer, lattices can become sparser.",
        Core::Type<s32>::max,
        1);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramMaximumStableDelay(
        "maximum-stable-delay",
        "Introduce a cutoff point at `current-time` - `delay`. Every hypothesis that disagrees with the current best anywhere before the cutoff gets pruned."
        "This way words in the traceback become stable after at most `delay` frames.",
        Core::Type<int>::max,
        0);

const Core::ParameterInt LexiconfreeTimesyncBeamSearch::paramMaximumStableDelayPruningInterval(
        "maximum-stable-delay-pruning-interval",
        "Interval of search steps after which the maximum-stable-delay-pruning gets applied.",
        10,
        1);

const Core::Choice LexiconfreeTimesyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "on", RecombinationModeOn,
        Core::Choice::endMark());

const Core::ParameterChoice LexiconfreeTimesyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined.",
        RecombinationModeOn);

LexiconfreeTimesyncBeamSearch::LexiconfreeTimesyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          scoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          blankLabelIndex_(paramBlankLabelIndex(config)),
          silenceLabelIndex_(paramSilenceLabelIndex(config)),
          sentenceEndLemma_(),
          sentenceEndLabelIndex_(paramSentenceEndLabelIndex(config)),
          collapseRepeatedLabels_(paramCollapseRepeatedLabels(config)),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
          maximumStableDelay_(paramMaximumStableDelay(config)),
          maximumStableDelayPruningInterval_(paramMaximumStableDelayPruningInterval(config)),
          recombinationEnabled_(paramRecombinationMode(config) == RecombinationModeOn),
          maxExtensionsPerHyp_(Core::Type<size_t>::max),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          debugChannel_(config, "debug"),
          labelScorers_(),
          beam_(),
          hypIndexToContextIndexMap_(),
          extensions_(),
          newBeam_(),
          scoringContexts_(),
          tempHypotheses_(),
          initializationTime_(),
          featureProcessingTime_(),
          numInputHyps_("num-input-hyps"),
          numExtensionsAfterPrePruning_("num-extensions-after-pre-pruning"),
          numHypsAfterRecombination_("num-hyps-after-recombination"),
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

    useBlank_ = blankLabelIndex_ != Nn::invalidLabelIndex;
    if (useBlank_) {
        log() << "Use blank label with index " << blankLabelIndex_;
    }

    useSilence_ = silenceLabelIndex_ != Nn::invalidLabelIndex;
    if (useSilence_) {
        log() << "Use silence label with index " << silenceLabelIndex_;
    }

    for (size_t i = 0; i < scoreThresholds_.size(); ++i) {
        useScorePruning_.push_back(scoreThresholds_[i] != Core::Type<Score>::max);
    }

    // Extensions are created by the first scorer, so only its settings matter
    if (paramMaxExtensionsPerHyp(config) != Core::Type<s32>::max) {
        maxExtensionsPerHyp_ = paramMaxExtensionsPerHyp(config);
    }
    else if (not maxBeamSizes_.empty() and not useScorePruning_.empty() and not useScorePruning_.front()) {
        maxExtensionsPerHyp_ = maxBeamSizes_.front();
    }

    useSentenceEnd_ = sentenceEndLabelIndex_ != Nn::invalidLabelIndex;
    if (useSentenceEnd_) {
        log() << "Use sentence end label with index " << sentenceEndLabelIndex_;
    }
}

Speech::ModelCombination::Mode LexiconfreeTimesyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon;
}

bool LexiconfreeTimesyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_      = modelCombination.lexicon();
    labelScorers_ = modelCombination.labelScorers();

    allTokens_.clear();
    auto const lemmaRange = lexicon_->lemmas();
    for (auto lemmaIt = lemmaRange.first; lemmaIt != lemmaRange.second; ++lemmaIt) {
        allTokens_.push_back((*lemmaIt)->id());
    }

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
            useBlank_        = true;
            log() << "Use blank index " << blankLabelIndex_ << " inferred from lexicon";
        }
        else if (blankLabelIndex_ != static_cast<Nn::LabelIndex>(blankLemma->id())) {
            warning() << "Blank lemma exists in lexicon with id " << blankLemma->id() << " but is overwritten by config parameter with value " << blankLabelIndex_;
        }
    }

    auto silenceLemma = lexicon_->specialLemma("silence");
    if (silenceLemma) {
        if (silenceLabelIndex_ == Nn::invalidLabelIndex) {
            silenceLabelIndex_ = silenceLemma->id();
            useSilence_        = true;
            log() << "Use silence index " << silenceLabelIndex_ << " inferred from lexicon";
        }
        else if (silenceLabelIndex_ != static_cast<Nn::LabelIndex>(silenceLemma->id())) {
            warning() << "Silence lemma exists in lexicon with id " << silenceLemma->id() << " but is overwritten by config parameter with value " << silenceLabelIndex_;
        }
    }

    nonWordLabelIndices_.clear();
    for (auto const* lemma : lexicon_->specialLemmas("nonword")) {
        nonWordLabelIndices_.push_back(lemma->id());
    }
    std::sort(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end());
    if (not nonWordLabelIndices_.empty()) {
        log() << "Use " << nonWordLabelIndices_.size() << " nonword labels inferred from lexicon";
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
    else {  // Retrieve sentenceEndLemma_ from the lexicon through its label index
        auto lemmas = lexicon_->lemmas();
        for (auto lemmaIt = lemmas.first; lemmaIt != lemmas.second; ++lemmaIt) {
            const Bliss::Lemma* lemma(*lemmaIt);
            Nn::LabelIndex      tokenIdx = lemma->id();
            if (tokenIdx == sentenceEndLabelIndex_) {
                sentenceEndLemma_ = lemma;
                break;
            }
        }
    }

    return true;
}

Core::Status LexiconfreeTimesyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
    // A previous segment that failed or was never finished may have left its element open
    closeSearchSteps();

    initializationTime_.reset();
    featureProcessingTime_.reset();
    finalizeScoringTime_.reset();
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
    numExtensionsAfterPrePruning_.clear();
    numHypsAfterRecombination_.clear();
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

Core::Status LexiconfreeTimesyncBeamSearch::finishSegment() {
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

Core::Status LexiconfreeTimesyncBeamSearch::putFeature(Nn::DataView const& feature) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInput(feature);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Status LexiconfreeTimesyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInputs(features, nTimesteps);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Ref<const Traceback> LexiconfreeTimesyncBeamSearch::getCurrentBestTraceback() const {
    return getBestHypothesis().trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> LexiconfreeTimesyncBeamSearch::getCurrentBestWordLattice() const {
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

Core::Ref<const LatticeTrace> LexiconfreeTimesyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getBestHypothesis().trace;
}

Core::Ref<const LatticeTrace> LexiconfreeTimesyncBeamSearch::getCommonPrefix() const {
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

void LexiconfreeTimesyncBeamSearch::cutTracesBefore(Core::Ref<const LatticeTrace> const& trace) {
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

Core::Expected<bool> LexiconfreeTimesyncBeamSearch::decodeStep() {
    if (finishedSegment_) {
        return false;
    }

    recognitionTime_.start();

    auto hasExtensions = scoreAndPruneExtensions();

    if (not hasExtensions or not *hasExtensions) {
        closeStepStatistics();
        recognitionTime_.stop();
        if (not hasExtensions) {
            return std::unexpected(closeSearchStepsOnError(hasExtensions.error()));
        }
        return false;
    }

    buildNewBeamTime_.start();
    auto status = buildNewBeamFromExtensions();
    buildNewBeamTime_.stop();
    if (not status.ok()) {
        closeStepStatistics();
        recognitionTime_.stop();
        return std::unexpected(closeSearchStepsOnError(status));
    }

    // Recombine hypotheses with the same scoring context, keeping only the best
    recombinationTime_.start();
    recombination(newBeam_);
    recombinationTime_.stop();
    numHypsAfterRecombination_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-recombination", newBeam_.size());
    }

    beamPruningTime_.start();
    scorePruning(newBeam_, Core::Type<Score>::max, maxBeamSizes_[labelScorers_.size() - 1]);
    beamPruningTime_.stop();
    numHypsAfterPruning_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-pruning", newBeam_.size()) + Core::XmlAttribute("scorer", labelScorers_.size());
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
            stepwiseStatisticsChannel_ << Core::XmlFull("num-hyps-after-maximum-stable-delay-pruning", beam_.size());
        }
    }

    // Counted after all pruning of this step, including maximum-stable-delay pruning
    numActiveHyps_ += beam_.size();

    recognitionTime_.stop();

    logStepStatistics();
    return true;
}

LexiconfreeTimesyncBeamSearch::LabelHypothesis const& LexiconfreeTimesyncBeamSearch::getBestHypothesis() const {
    verify(not beam_.empty());

    return *std::min_element(beam_.begin(), beam_.end());
}

LexiconfreeTimesyncBeamSearch::LabelHypothesis const& LexiconfreeTimesyncBeamSearch::getWorstHypothesis() const {
    verify(not beam_.empty());

    return *std::max_element(beam_.begin(), beam_.end());
}

void LexiconfreeTimesyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }
}

void LexiconfreeTimesyncBeamSearch::logOwnStatistics() const {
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
    statisticsChannel_ << Core::XmlOpen("finalize-time") + Core::XmlAttribute("total", finalizeTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("scoring-time", finalizeScoringTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("finalize-time");
    statisticsChannel_ << Core::XmlClose("timing-statistics");
    statisticsChannel_ << Core::XmlOpen("search-statistics");
    numInputHyps_.write(statisticsChannel_);
    numExtensionsAfterPrePruning_.write(statisticsChannel_);
    for (size_t i = 0ul; i < numHypsAfterIntermediatePruning_.size(); ++i) {
        numHypsAfterIntermediatePruning_[i].write(statisticsChannel_, {Core::XmlAttribute("scorer", i + 1)});
    }
    numHypsAfterRecombination_.write(statisticsChannel_);
    numHypsAfterPruning_.write(statisticsChannel_);
    numActiveHyps_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Nn::TransitionType LexiconfreeTimesyncBeamSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const {
    bool prevIsBlank = (useBlank_ and prevLabel == blankLabelIndex_);
    bool nextIsBlank = (useBlank_ and nextLabel == blankLabelIndex_);

    bool prevIsSilence = (useSilence_ and prevLabel == silenceLabelIndex_);
    bool nextIsSilence = (useSilence_ and nextLabel == silenceLabelIndex_);

    bool prevIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), prevLabel);
    bool nextIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), nextLabel);

    if (prevLabel == Nn::invalidLabelIndex) {
        if (nextIsBlank) {
            return Nn::TransitionType::INITIAL_BLANK;
        }
        else if (nextIsSilence) {
            return Nn::TransitionType::INITIAL_SILENCE;
        }
        else if (nextIsNonWord) {
            return Nn::TransitionType::INITIAL_NONWORD;
        }
        else {
            return Nn::TransitionType::INITIAL_LABEL;
        }
    }

    if (prevIsBlank) {
        if (nextIsBlank) {
            return Nn::TransitionType::BLANK_LOOP;
        }
        else if (nextIsNonWord) {
            return Nn::TransitionType::BLANK_TO_NONWORD;
        }
        else {
            return Nn::TransitionType::BLANK_TO_LABEL;
        }
    }
    else if (prevIsSilence) {
        if (nextIsSilence) {
            return Nn::TransitionType::SILENCE_LOOP;
        }
        else if (nextIsNonWord) {
            return Nn::TransitionType::SILENCE_TO_NONWORD;
        }
        else {
            return Nn::TransitionType::SILENCE_TO_LABEL;
        }
    }
    else if (prevIsNonWord) {
        if (nextIsBlank) {
            return Nn::TransitionType::NONWORD_TO_BLANK;
        }
        else if (nextIsSilence) {
            return Nn::TransitionType::NONWORD_TO_SILENCE;
        }
        else if (nextIsNonWord) {
            return (collapseRepeatedLabels_ and prevLabel == nextLabel) ? Nn::TransitionType::NONWORD_LOOP : Nn::TransitionType::NONWORD_TO_NONWORD;
        }
        else {
            return Nn::TransitionType::NONWORD_TO_LABEL;
        }
    }
    else {
        if (nextIsBlank) {
            return Nn::TransitionType::LABEL_TO_BLANK;
        }
        else if (nextIsSilence) {
            return Nn::TransitionType::LABEL_TO_SILENCE;
        }
        else if (nextIsNonWord) {
            return Nn::TransitionType::LABEL_TO_NONWORD;
        }
        else if (collapseRepeatedLabels_ and prevLabel == nextLabel) {
            return Nn::TransitionType::LABEL_LOOP;
        }
        else {
            return Nn::TransitionType::LABEL_TO_LABEL;
        }
    }
}

template<typename Element>
void LexiconfreeTimesyncBeamSearch::scorePruning(std::vector<Element>& hypotheses, Score relativeThreshold, size_t maxBeamSize) {
    hypotheses.erase(
            std::remove_if(
                    hypotheses.begin(),
                    hypotheses.end(),
                    [](auto const& hyp) { return isInfinite(hyp.score); }),
            hypotheses.end());

    if (hypotheses.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and hypotheses.size() > maxBeamSize) {
        // Plain max beam size pruning: keep exactly the maxBeamSize best hypotheses
        std::nth_element(hypotheses.begin(), hypotheses.begin() + maxBeamSize, hypotheses.end(), [](auto const& a, auto const& b) { return a.score < b.score; });
        hypotheses.resize(maxBeamSize);
    }

    if (hypotheses.size() <= maxBeamSize and relativeThreshold == Core::Type<Score>::max) {
        // Neither relative score pruning nor max beam size pruning triggers
        return;
    }

    // Find ranges for score histogram and setting absolute threshold
    Score lowerScore = Core::Type<Score>::max;
    Score upperScore = Core::Type<Score>::min;

    for (auto const& hyp : hypotheses) {
        lowerScore = std::min(lowerScore, hyp.score);
        upperScore = std::max(upperScore, hyp.score);
    }

    if (lowerScore == upperScore) {
        // All scores are the same (usually only happens when exactly 1 hyp is active)
        if (hypotheses.size() > maxBeamSize) {
            hypotheses.resize(maxBeamSize);
        }
        return;
    }

    Score absoluteThreshold = upperScore;

    // Pruning by relative score threshold
    if (relativeThreshold != Core::Type<Score>::max) {
        absoluteThreshold = lowerScore + relativeThreshold;
    }

    // Pruning by max beam size
    if (hypotheses.size() > maxBeamSize) {
        scoreHistogram_.clear();
        scoreHistogram_.setLimits(lowerScore, upperScore);

        for (auto const& hyp : hypotheses) {
            scoreHistogram_ += hyp.score;
        }

        absoluteThreshold = std::min(absoluteThreshold, scoreHistogram_.quantile(maxBeamSize));
    }

    if (absoluteThreshold >= upperScore) {
        // Nothing will be pruned
        return;
    }

    // Remove elements with score > absoluteThreshold
    hypotheses.erase(
            std::remove_if(
                    hypotheses.begin(),
                    hypotheses.end(),
                    [absoluteThreshold](auto const& hyp) { return hyp.score > absoluteThreshold; }),
            hypotheses.end());
}

void LexiconfreeTimesyncBeamSearch::recombination(std::vector<LexiconfreeTimesyncBeamSearch::LabelHypothesis>& hypotheses) {
    if (not recombinationEnabled_) {
        return;
    }

    // Represents a unique combination of currentToken and scoringContext
    struct RecombinationContext {
        Nn::LabelIndex                     currentToken;
        std::vector<Nn::ScoringContextRef> scoringContexts;

        RecombinationContext(LabelHypothesis const& hyp)
                : currentToken(hyp.currentToken), scoringContexts(hyp.scoringContexts) {}

        bool operator==(RecombinationContext const& other) const {
            if (currentToken != other.currentToken) {
                return false;
            }
            if (scoringContexts.size() != other.scoringContexts.size()) {
                return false;
            }
            for (size_t i = 0ul; i < scoringContexts.size(); ++i) {
                if (not Nn::ScoringContextEq{}(scoringContexts[i], other.scoringContexts[i])) {
                    return false;
                }
            }
            return true;
        }
    };
    struct RecombinationContextHash {
        size_t operator()(RecombinationContext const& context) const {
            size_t hash = context.currentToken;
            for (auto const& scoringContext : context.scoringContexts) {
                hash = Core::combineHashes(hash, Nn::ScoringContextHash{}(scoringContext));
            }
            return hash;
        }
    };

    tempHypotheses_.clear();
    // Reserve capacity because future reallocations would break the raw pointer we are storing later
    tempHypotheses_.reserve(hypotheses.size());
    // Map each unique ScoringContext in newHypotheses to its hypothesis
    std::unordered_map<RecombinationContext, LabelHypothesis*, RecombinationContextHash> seenScoringContexts;
    for (auto const& hyp : hypotheses) {
        // Use try_emplace to check if the scoring context already exists and create a new entry if not at the same time
        auto [it, inserted] = seenScoringContexts.try_emplace({hyp}, nullptr);

        if (inserted) {
            // First time seeing this scoring context so move it over to `newHypotheses`
            tempHypotheses_.push_back(std::move(hyp));
            it->second = &tempHypotheses_.back();
        }
        else {
            verify(not hyp.trace->sibling);

            auto* existingHyp = it->second;
            if (hyp.score < existingHyp->score) {
                // New hyp is better -> replace in `newHypotheses` and add existing one as sibling
                hyp.trace->sibling = existingHyp->trace;
                *existingHyp       = std::move(hyp);  // Overwrite in-place
            }
            else {
                // New hyp is worse -> add to existing one as sibling
                hyp.trace->sibling          = existingHyp->trace->sibling;
                existingHyp->trace->sibling = hyp.trace;
            }
        }
    }

    hypotheses.swap(tempHypotheses_);
}

Core::Expected<bool> LexiconfreeTimesyncBeamSearch::scoreAndPruneExtensions() {
    /*
     * We collect the scoring contexts that need to be passed to the LabelScorer into `scoringContexts_`.
     * `hypIndexToContextIndexMap_` maps a beam index to the position of its context in `scoringContexts_`,
     * i.e. beam_[i].scoringContexts.front() == scoringContexts_[hypIndexToContextIndexMap_[i]].
     * For the first label scorer this is just the identity mapping (hypIndexToContextIndexMap_[i] == i). For each
     * subsequent scorer the list is rebuilt by `prepareNextScoringContexts`.
     */
    extensions_.clear();
    scoringContexts_.clear();
    scoringContexts_.reserve(beam_.size());
    hypIndexToContextIndexMap_.resize(beam_.size());
    std::iota(hypIndexToContextIndexMap_.begin(), hypIndexToContextIndexMap_.end(), 0ul);

    for (auto const& hyp : beam_) {
        scoringContexts_.push_back(hyp.scoringContexts.front());
    }

    // The number of hypotheses handed to the first label scorer
    size_t const numScoredHyps = scoringContexts_.size();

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

        if (extensions_.empty()) {
            return false;
        }

        if (scorerIdx == 0ul) {
            // Counted only now, so that a step which can't be scored yet leaves no trace in the
            // statistics and doesn't claim a step number
            openStepStatistics();
            numInputHyps_ += numScoredHyps;
            numExtensionsAfterPrePruning_ += extensions_.size();
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlFull("num-input-hyps", numScoredHyps);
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
            return false;
        }

        if (not isLastScorer) {
            prepareNextScoringContexts(scorerIdx);
        }
    }

    return not extensions_.empty();
}

void LexiconfreeTimesyncBeamSearch::readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const {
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
void LexiconfreeTimesyncBeamSearch::forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, Nn::LabelIndex currentToken, Visitor&& visit) {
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

    // The labels the view covers (sentence-end is never extended)
    if (maxExtensionsPerHyp_ == Core::Type<size_t>::max) {
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx < numTokens and tokenIdx != sentenceEndLabelIndex_) {
                visit(tokenIdx, std::optional<Score>(score));
            }
        });
    }
    else {
        // Limit them to the `maxExtensionsPerHyp_` best. The score is only part of the extension score if the
        // transition is scored. Otherwise, the token can't be ranked and is always kept because dropping it would
        // change the results.
        auto& heap = tokenSelectionHeap_;
        heap.clear();
        selectedTokens_.clear();
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx >= numTokens or tokenIdx == sentenceEndLabelIndex_) {
                return;
            }
            if (not labelScorers_.front()->scoresTransition(inferTransitionType(currentToken, tokenIdx))) {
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

    // Transitions without a new label (blank, silence, nonwords, label loop) are candidates even if the view doesn't
    // cover their label
    std::array<Nn::LabelIndex, 3> extraTokens = {useBlank_ ? blankLabelIndex_ : Nn::invalidLabelIndex,
                                                 useSilence_ ? silenceLabelIndex_ : Nn::invalidLabelIndex,
                                                 collapseRepeatedLabels_ ? currentToken : Nn::invalidLabelIndex};
    for (size_t i = 0ul; i < extraTokens.size(); ++i) {
        auto tokenIdx    = extraTokens[i];
        bool isDuplicate = std::find(extraTokens.begin(), extraTokens.begin() + i, tokenIdx) != extraTokens.begin() + i;
        if (tokenIdx < numTokens and tokenIdx != sentenceEndLabelIndex_ and not isDuplicate and not scoreSpan->score(tokenIdx)) {
            visit(tokenIdx, std::nullopt);
        }
    }
    for (auto tokenIdx : nonWordLabelIndices_) {
        bool isDuplicate = std::find(extraTokens.begin(), extraTokens.end(), tokenIdx) != extraTokens.end();
        if (tokenIdx < numTokens and tokenIdx != sentenceEndLabelIndex_ and not isDuplicate and not scoreSpan->score(tokenIdx)) {
            visit(tokenIdx, std::nullopt);
        }
    }
}

void LexiconfreeTimesyncBeamSearch::createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    // Assume the output labels are stored as lexicon lemma orth and ordered consistently with NN output index
    auto        lemmas           = lexicon_->lemmas();
    auto const& labelScorer      = labelScorers_.front();
    Score       currentBestScore = Core::Type<Score>::max;

    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto const& hyp           = beam_[hypIndex];
        auto        contextIndex  = hypIndexToContextIndexMap_[hypIndex];
        auto const& scoreAccessor = scoreAccessors[contextIndex];
        if (not scoreAccessor) {
            // No extensions for hyps that couldn't be scored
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
            if (useScorePruning_.front() and extScore > currentBestScore + scoreThresholds_.front()) {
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

        forEachCandidate(scoreSpan, hyp.currentToken, addExtension);
    }
}

void LexiconfreeTimesyncBeamSearch::updateExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    auto const& labelScorer = labelScorers_[scorerIdx];

    for (auto& ext : extensions_) {
        if (not labelScorer->scoresTransition(ext.transitionType)) {
            continue;
        }
        auto        contextIndex  = hypIndexToContextIndexMap_[ext.baseHypIndex];
        auto const& scoreAccessor = scoreAccessors[contextIndex];
        if (not scoreAccessor) {
            // Extension is not scorable so set the score to max in order to prune it later
            ext.score = Core::Type<Score>::max;
            continue;
        }

        auto const& scoreSpan = scoreSpans[contextIndex];
        ext.score += Nn::lookupScore(scoreSpan, *scoreAccessor, ext.transitionType, ext.nextToken);
        ext.timeframe = std::max(ext.timeframe, scoreTimes[contextIndex]);
    }
}

void LexiconfreeTimesyncBeamSearch::prepareNextScoringContexts(size_t scorerIdx) {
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

Core::Status LexiconfreeTimesyncBeamSearch::buildNewBeamFromExtensions() {
    newBeam_.clear();
    for (auto const& extension : extensions_) {
        auto const& baseHyp = beam_[extension.baseHypIndex];

        std::vector<Nn::ScoringContextRef> newScoringContexts;
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            newScoringContexts.push_back(TRY(labelScorers_[scorerIdx]->extendedScoringContext(baseHyp.scoringContexts[scorerIdx], extension.nextToken, extension.transitionType)));
        }

        newBeam_.push_back({baseHyp, extension, newScoringContexts});
    }
    return Core::Status();
}

void LexiconfreeTimesyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void LexiconfreeTimesyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void LexiconfreeTimesyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void LexiconfreeTimesyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status LexiconfreeTimesyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

template void LexiconfreeTimesyncBeamSearch::scorePruning<LexiconfreeTimesyncBeamSearch::ExtensionCandidate>(std::vector<LexiconfreeTimesyncBeamSearch::ExtensionCandidate>&, Score, size_t);
template void LexiconfreeTimesyncBeamSearch::scorePruning<LexiconfreeTimesyncBeamSearch::LabelHypothesis>(std::vector<LexiconfreeTimesyncBeamSearch::LabelHypothesis>&, Score, size_t);

void LexiconfreeTimesyncBeamSearch::logStepStatistics() {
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

Core::Status LexiconfreeTimesyncBeamSearch::finalizeHypotheses() {
    if (not useSentenceEnd_) {
        return Core::Status();
    }

    // Create extensions for all hypotheses in beam
    extensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto& hyp = beam_[hypIndex];
        extensions_.push_back(
                {.nextToken      = sentenceEndLabelIndex_,
                 .pron           = sentenceEndLemma_->pronunciations().first,
                 .score          = hyp.score,
                 .timeframe      = 0,
                 .transitionType = Nn::TransitionType::SENTENCE_END,
                 .baseHypIndex   = hypIndex});
    }

    // Score sentence-end with all label scorers
    for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
        if (not labelScorers_[scorerIdx]->scoresTransition(Nn::TransitionType::SENTENCE_END)) {
            continue;
        }

        scoringContexts_.clear();
        for (auto const& hyp : beam_) {
            scoringContexts_.push_back(hyp.scoringContexts[scorerIdx]);
        }

        std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors;
        {
            Core::StopWatch::Scope scoringTimer(finalizeScoringTime_);
            scoreAccessors = TRY(labelScorers_[scorerIdx]->getScoreAccessors(scoringContexts_));
        }

        for (size_t extensionIdx = 0ul; extensionIdx < extensions_.size(); ++extensionIdx) {
            if (not scoreAccessors[extensionIdx]) {
                continue;
            }
            auto& ext   = extensions_[extensionIdx];
            auto  score = (*scoreAccessors[extensionIdx])->getScore(ext.transitionType, ext.nextToken);
            ext.score += score;
            ext.timeframe = std::max(ext.timeframe, (*scoreAccessors[extensionIdx])->getTime());
        }
    }

    tempHypotheses_.clear();
    for (size_t extensionIdx = 0ul; extensionIdx < extensions_.size(); ++extensionIdx) {
        auto&       ext     = extensions_[extensionIdx];
        auto const& baseHyp = beam_[ext.baseHypIndex];
        // The scoring context is not updated as no further scoring is done afterwards
        tempHypotheses_.push_back({baseHyp, ext, baseHyp.scoringContexts});
    }

    beam_.swap(tempHypotheses_);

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

void LexiconfreeTimesyncBeamSearch::maximumStableDelayPruning() {
    // Count decoded frames rather than search steps, which also include vertical transitions
    size_t numFrames = 0ul;
    for (auto const& hyp : beam_) {
        numFrames = std::max<size_t>(numFrames, hyp.trace->time);
    }
    if (numFrames + 1 <= maximumStableDelay_) {
        return;
    }

    auto cutoff  = numFrames + 1 - maximumStableDelay_;
    auto isPause = [this](Bliss::Lemma const* lemma) {
        if (not lemma) {
            return false;
        }
        Nn::LabelIndex tokenIdx = lemma->id();
        return (useBlank_ and tokenIdx == blankLabelIndex_) or (useSilence_ and tokenIdx == silenceLabelIndex_);
    };

    std::vector<StableDelayPruning::Hypothesis> hyps;
    hyps.reserve(beam_.size());
    for (auto& hyp : beam_) {
        // The head trace is the current token, which is replaced by a copy with a later end time on label loops
        bool                traceIsOpen = hyp.currentToken != Nn::invalidLabelIndex;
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
