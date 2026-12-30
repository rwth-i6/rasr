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

#include "TreeTimesyncBeamSearch.hh"

#include <algorithm>
#include <strings.h>

#include <Am/ClassicStateModel.hh>
#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Lattice/LatticeAdaptor.hh>
#include <Lm/BackingOff.hh>
#include <Lm/Module.hh>
#include <Math/Utilities.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/Module.hh>
#include <Search/StableDelayPruning.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>

namespace {

enum RecombinationMode {
    RecombinationModeOff,
    RecombinationModeOn,
};

}  // namespace

namespace Search {

/*
 * =======================
 * === LabelHypothesis ===
 * =======================
 */

TreeTimesyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          currentState(invalidTreeNodeIndex),
          lookahead(),
          lmHistory(),
          lookaheadHistory(),
          timeframe(0),
          score(0.0),
          lookaheadScore(0.0),
          lookaheadBackOff(0.0),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {})))
#ifdef SEARCHV2_DEBUG
          ,
          tokenSequence(),
          tokenScoreDeltas(),
          tokenTimeframes()
#endif
{
}

TreeTimesyncBeamSearch::LabelHypothesis::LabelHypothesis(
        TreeTimesyncBeamSearch::LabelHypothesis const&              base,
        TreeTimesyncBeamSearch::WithinWordExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                   newScoringContexts)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          currentState(extension.nextState),
          lookahead(extension.lookahead),
          lmHistory(base.lmHistory),
          lookaheadHistory(base.lookaheadHistory),
          timeframe(extension.timeframe),
          score(extension.score),
          lookaheadScore(extension.lookaheadScore),
          lookaheadBackOff(extension.lookaheadBackOff),
          trace(base.trace)
#ifdef SEARCHV2_DEBUG
          ,
          tokenSequence(base.tokenSequence),
          tokenScoreDeltas(base.tokenScoreDeltas),
          tokenTimeframes(base.tokenTimeframes)
#endif
{
#ifdef SEARCHV2_DEBUG
    tokenSequence.push_back(extension.nextToken);
    tokenScoreDeltas.push_back(extension.score - base.score);
    tokenTimeframes.push_back(extension.timeframe);
#endif
}

TreeTimesyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LabelHypothesis const&                                   base,
        TreeTimesyncBeamSearch::WordEndExtensionCandidate const& extension,
        Lm::History const&                                       newLmHistory,
        LanguageModelLookahead::ContextLookaheadReference const  newLookahead,
        Lm::History const&                                       newLookaheadHistory,
        Score                                                    newLookaheadBackOff)
        : scoringContexts(base.scoringContexts),
          currentToken(base.currentToken),
          currentState(extension.rootState),
          lookahead(newLookahead),
          lmHistory(newLmHistory),
          lookaheadHistory(newLookaheadHistory),
          timeframe(base.timeframe),
          score(extension.score),
          lookaheadScore(0.0),
          lookaheadBackOff(newLookaheadBackOff)
#ifdef SEARCHV2_DEBUG
          ,
          tokenSequence(base.tokenSequence),
          tokenScoreDeltas(base.tokenScoreDeltas),
          tokenTimeframes(base.tokenTimeframes)
#endif
{
    auto newLmScore   = score - base.score;
    auto totalLmScore = base.trace->score.lm + newLmScore;
    auto totalAmScore = score - totalLmScore;

    // Only increment timeframe when not SENTENCE_END
    auto trace_timeframe = extension.transitionType == Nn::TransitionType::SENTENCE_END ? base.timeframe : base.timeframe + 1;

    // Create a successor trace item from base
    trace = Core::ref(new LatticeTrace(
            base.trace,
            extension.pron,
            trace_timeframe,
            {totalAmScore, totalLmScore},
            {}));
}

std::string TreeTimesyncBeamSearch::LabelHypothesis::toString() const {
    std::stringstream ss;
    ss << "Score: " << score << ", current state: " << currentState << ", traceback: ";

    auto traceback = trace->performTraceback();

    for (auto& item : *traceback) {
        if (item.pronunciation and item.pronunciation->lemma()) {
            ss << item.pronunciation->lemma()->symbol() << " ";
        }
    }

#ifdef SEARCHV2_DEBUG
    ss << ", tokens: ";
    for (auto token : tokenSequence) {
        ss << token << " ";
    }
    ss << ", token score deltas: ";
    for (auto scoreDelta : tokenScoreDeltas) {
        ss << scoreDelta << " ";
    }
    ss << ", token timeframes: ";
    for (auto tf : tokenTimeframes) {
        ss << tf << " ";
    }
#endif

    return ss.str();
}

/*
 * ==============================
 * === TreeTimesyncBeamSearch ===
 * ==============================
 */

const Core::ParameterIntVector TreeTimesyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of within-word hypotheses in the search beam. Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterInt TreeTimesyncBeamSearch::paramMaxWordEndBeamSize(
        "max-word-end-beam-size",
        "Maximum number of word-end hypotheses in the search beam. If not set, global beam pruning will be done and word-end hypotheses will not be pruned separately.",
        std::numeric_limits<int>::max(), 0);

const Core::ParameterFloatVector TreeTimesyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune any within-word hypotheses with a score that is at least this much worse than the best hypothesis. Pruning is applied after each intermediate label scorer.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterFloat TreeTimesyncBeamSearch::paramWordEndScoreThreshold(
        "word-end-score-threshold",
        "Prune any word-end hypothesis with a score that is at least this much worse than the best word-end hypothesis. This threshold is relative to the score-threshold. \
        If not set, global score pruning will be done and word-end hypotheses will not be pruned separately.",
        Core::Type<Score>::max, 0);

const Core::ParameterInt TreeTimesyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool TreeTimesyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterBool TreeTimesyncBeamSearch::paramCollapseRepeatedLabels(
        "collapse-repeated-labels",
        "Collapse repeated emission of the same label into one output. If false, every emission is treated like a new output.",
        false);

const Core::ParameterBool TreeTimesyncBeamSearch::paramLmLookahead(
        "lm-lookahead",
        "Enable language model lookahead.",
        false);

const Core::ParameterBool TreeTimesyncBeamSearch::paramSeparateLookaheadLm(
        "separate-lookahead-lm",
        "Use a separate LM for lookahead.",
        false);

const Core::ParameterBool TreeTimesyncBeamSearch::paramSparseLmLookAhead(
        "sparse-lm-lookahead",
        "Use sparse n-gram LM lookahead.",
        true);

const Core::ParameterBool TreeTimesyncBeamSearch::paramSentenceEndFallBack(
        "sentence-end-fall-back",
        "Allow for fallback solution if no active word-end hypothesis exists at the end of a segment.",
        true);

const Core::ParameterInt TreeTimesyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

const Core::ParameterInt TreeTimesyncBeamSearch::paramMaximumStableDelay(
        "maximum-stable-delay",
        "Introduce a cutoff point at `current-time` - `delay`. Every hypothesis that disagrees with the current best anywhere before the cutoff gets pruned."
        "This way words in the traceback become stable after at most `delay` frames.",
        Core::Type<int>::max,
        0);

const Core::ParameterInt TreeTimesyncBeamSearch::paramMaximumStableDelayPruningInterval(
        "maximum-stable-delay-pruning-interval",
        "Interval of search steps after which the maximum-stable-delay-pruning gets applied.",
        10,
        1);

const Core::Choice TreeTimesyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "on", RecombinationModeOn,
        Core::Choice::endMark());

const Core::ParameterChoice TreeTimesyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined.",
        RecombinationModeOn);

TreeTimesyncBeamSearch::TreeTimesyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          maxWordEndBeamSize_(paramMaxWordEndBeamSize(config)),
          wordEndScoreThreshold_(paramWordEndScoreThreshold(config)),
          scoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          blankLabelIndex_(Nn::invalidLabelIndex),
          silenceLabelIndex_(Nn::invalidLabelIndex),
          blankLemma_(),
          silenceLemma_(),
          sentenceEndLemma_(),
          sentenceEndLabelIndex_(Nn::invalidLabelIndex),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
          maximumStableDelay_(paramMaximumStableDelay(config)),
          maximumStableDelayPruningInterval_(paramMaximumStableDelayPruningInterval(config)),
          useBlank_(),
          useSilence_(),
          collapseRepeatedLabels_(paramCollapseRepeatedLabels(config)),
          sentenceEndFallback_(paramSentenceEndFallBack(config)),
          recombinationEnabled_(paramRecombinationMode(config) == RecombinationModeOn),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          labelScorers_(),
          nonWordLemmas_(),
          debugChannel_(config, "debug"),
          enableLmLookahead_(paramLmLookahead(config)),
          separateLookaheadLm_(paramSeparateLookaheadLm(config)),
          sparseLmLookahead_(paramSparseLmLookAhead(config)),
          hypIndexToContextIndexMap_(),
          withinWordExtensions_(),
          wordEndExtensions_(),
          beam_(),
          newBeam_(),
          wordEndHypotheses_(),
          scoringContexts_(),
          tempHypotheses_(),
          currentSearchStep_(0ul),
          finishedSegment_(false),
          searchStepsOpen_(false),
          initializationTime_(),
          featureProcessingTime_(),
          numInputHyps_("num-input-hyps"),
          numWithinWordExtensionsAfterPrePruning_("num-within-word-extensions-after-pre-pruning"),
          numWithinWordHypsAfterRecombination_("num-within-word-hyps-after-recombination"),
          numWithinWordHypsAfterPruning_("num-within-word-hyps-after-pruning"),
          numWordEndExtensionsBeforePruning_("num-word-end-extensions-before-pruning"),
          numWordEndHypsAfterScorePruning_("num-word-end-hyps-after-score-pruning"),
          numWordEndHypsAfterRecombination_("num-word-end-hyps-after-recombination"),
          numWordEndHypsAfterBeamPruning_("num-word-end-hyps-after-beam-pruning"),
          numActiveHyps_("num-active-hyps"),
          numActiveTrees_("num-active-trees") {
    auto maxBeamSizes = paramMaxBeamSizes(config);
    maxBeamSizes_.insert(maxBeamSizes_.begin(), maxBeamSizes.begin(), maxBeamSizes.end());

    auto scoreThresholds = paramScoreThresholds(config);
    scoreThresholds_.insert(scoreThresholds_.begin(), scoreThresholds.begin(), scoreThresholds.end());
    // Fill up with default value
    for (size_t i = scoreThresholds_.size(); i < maxBeamSizes_.size(); ++i) {
        scoreThresholds_.push_back(Core::Type<Score>::max);
    }

    if (scoreThresholds_.back() == Core::Type<Score>::max and wordEndScoreThreshold_ != Core::Type<Score>::max) {
        error() << "Word-end score-threshold which is relative to the score-threshold is set, but score-threshold is not set";
    }
    if (wordEndScoreThreshold_ != Core::Type<Score>::max) {
        log() << "Use absolute word-end score-threshold of " << wordEndScoreThreshold_ * scoreThresholds_.back() << "; computed relative to within-word threshold " << scoreThresholds_.back() << " with factor " << wordEndScoreThreshold_;
        wordEndScoreThreshold_ *= scoreThresholds_.back();
    }
}

Speech::ModelCombination::Mode TreeTimesyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon | Speech::ModelCombination::useAcousticModel | Speech::ModelCombination::useLanguageModel;
}

Am::AcousticModel::Mode TreeTimesyncBeamSearch::requiredAcousticModel() const {
    return Am::AcousticModel::noEmissions;
}

bool TreeTimesyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_       = modelCombination.lexicon();
    labelScorers_  = modelCombination.labelScorers();
    acousticModel_ = modelCombination.acousticModel();
    languageModel_ = modelCombination.languageModel();

    if (labelScorers_.size() > maxBeamSizes_.size()) {
        error() << "Number of label scorers (" << labelScorers_.size() << ") exceeds number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }
    if (labelScorers_.size() < maxBeamSizes_.size()) {
        warning() << "Number of label scorers (" << labelScorers_.size() << ") is less than number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }

    // Per-scorer timers and statistics are indexed by label scorer. All statistics entries
    // share one name; the scorer is written as an attribute.
    numWithinWordHypsAfterIntermediatePruning_.resize(labelScorers_.size(), Core::Statistics<u32>("num-within-word-hyps-after-intermediate-pruning"));
    scoreAndPruneExtensionsTimes_.resize(labelScorers_.size());
    scoringTimes_.resize(labelScorers_.size());
    scoreReadoutTimes_.resize(labelScorers_.size());
    intermediatePruningTimes_.resize(labelScorers_.size());

    blankLemma_    = lexicon_->specialLemma("blank");
    silenceLemma_  = lexicon_->specialLemma("silence");
    nonWordLemmas_ = lexicon_->specialLemmas("nonword");

    network_ = Core::ref(new PersistentStateTree(
            config,
            acousticModel_,
            lexicon_,
            std::bind(
                    &Module_::createTreeBuilder,
                    &Search::Module::instance(),
                    std::placeholders::_1,
                    std::placeholders::_2,
                    std::placeholders::_3,
                    std::placeholders::_4,
                    std::placeholders::_5)));

    // Read the search tree from image or build it
    if (not network_->read()) {
        log() << "Persistent search tree image could not be loaded; building it";
        std::unique_ptr<AbstractTreeBuilder> builder = Search::Module::instance().createTreeBuilder(config, *lexicon_, *acousticModel_, *network_);
        builder->build();

        if (network_->write(0)) {
            log() << "Wrote search tree image to file";
        }
        else {
            log() << "Writing search tree image failed";
        }
    }

    if (blankLemma_) {
        blankLabelIndex_ = acousticModel_->emissionIndex(acousticModel_->blankAllophoneStateIndex());
        useBlank_        = true;
        log() << "Use blank label with index " << blankLabelIndex_;
    }
    else {
        blankLabelIndex_ = Nn::invalidLabelIndex;
        useBlank_        = false;
    }

    if (silenceLemma_) {
        silenceLabelIndex_ = acousticModel_->emissionIndex(acousticModel_->silenceAllophoneStateIndex());
        useSilence_        = true;
        log() << "Use silence label with index " << silenceLabelIndex_;
    }
    else {
        silenceLabelIndex_ = Nn::invalidLabelIndex;
        useSilence_        = false;
    }

    nonWordLabelIndices_.clear();
    for (auto const* lemma : nonWordLemmas_) {
        if (lemma->nPronunciations() == 0 or lemma->pronunciations().first->pronunciation()->length() == 0) {
            warning() << "Nonword lemma \"" << lemma->symbol() << "\" has no pronunciation and is ignored for the nonword transition types";
            continue;
        }
        auto const*             pron = lemma->pronunciations().first->pronunciation();
        Am::Allophone           allo(acousticModel_->phonology()->allophone(*pron, 0),
                                     Am::Allophone::isInitialPhone | Am::Allophone::isFinalPhone);
        Am::AllophoneStateIndex alloStateIdx = acousticModel_->allophoneStateAlphabet()->index(&allo, 0);
        nonWordLabelIndices_.push_back(acousticModel_->emissionIndex(alloStateIdx));
    }
    // Several nonword lemmas can share a label
    std::sort(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end());
    nonWordLabelIndices_.erase(std::unique(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end()), nonWordLabelIndices_.end());

    sentenceEndLemma_ = lexicon_->specialLemma("sentence-end");
    if (not sentenceEndLemma_) {
        sentenceEndLemma_ = lexicon_->specialLemma("sentence-boundary");
    }
    if (sentenceEndLemma_ and sentenceEndLemma_->nPronunciations() != 0 and sentenceEndLemma_->pronunciations().first->pronunciation()->length() > 0) {
        auto const* pron = sentenceEndLemma_->pronunciations().first->pronunciation();
        require(pron->length() == 1);
        Am::Allophone           allo(acousticModel_->phonology()->allophone(*pron, 0),
                                     Am::Allophone::isInitialPhone | Am::Allophone::isFinalPhone);
        Am::AllophoneStateIndex alloStateIdx = acousticModel_->allophoneStateAlphabet()->index(&allo, 0);

        sentenceEndLabelIndex_ = acousticModel_->emissionIndex(alloStateIdx);
        log() << "Use sentence-end label with index " << sentenceEndLabelIndex_;
    }
    else {
        sentenceEndLabelIndex_ = Nn::invalidLabelIndex;
    }

    for (const auto& lemma : {"silence", "blank"}) {
        if (lexicon_->specialLemma(lemma) and (lexicon_->specialLemma(lemma)->syntacticTokenSequence()).size() != 0) {
            warning("Special lemma \"%s\" will be scored by the language model. To prevent the LM from scoring it, set an empty syntactic token sequence for it in the lexicon.", lemma);
        }
    }

    // Create look-ups for state successors and exits of each state
    createSuccessorLookups();

    // Set lookahead LM
    if (enableLmLookahead_) {
        if (separateLookaheadLm_) {
            log() << "Use separate lookahead LM";
            lookaheadLm_ = Lm::Module::instance().createScaledLanguageModel(select("lookahead-lm"), lexicon_);
        }
        else if (languageModel_->lookaheadLanguageModel().get() != nullptr) {
            lookaheadLm_ = Core::Ref<Lm::ScaledLanguageModel>(new Lm::LanguageModelScaling(select("lookahead-lm"),
                                                                                           Core::Ref<Lm::LanguageModel>(const_cast<Lm::LanguageModel*>(languageModel_->lookaheadLanguageModel().get()))));
        }
        else {
            lookaheadLm_ = languageModel_;
        }

        if (sparseLmLookahead_ && !dynamic_cast<const Lm::BackingOffLm*>(lookaheadLm_->unscaled().get())) {
            warning() << "Not using sparse LM lookahead, because the LM is not a backing-off LM.";
            sparseLmLookahead_ = false;
        }

        lmLookahead_ = std::make_unique<LanguageModelLookahead>(Core::Configuration(config, "lm-lookahead"),
                                                                modelCombination.pronunciationScale(),
                                                                lookaheadLm_,
                                                                network_->structure,
                                                                network_->rootState,
                                                                network_->exits,
                                                                acousticModel_);
    }

    return true;
}

Core::Status TreeTimesyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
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
    withinWordLmLookaheadTime_.reset();
    buildWithinWordHypsTime_.reset();
    recombinationTime_.reset();
    beamPruningTime_.reset();
    wordEndExpansionTime_.reset();
    wordEndExtensionTime_.reset();
    wordEndScorePruningTime_.reset();
    wordEndHypBuildingTime_.reset();
    wordEndExtensionLmTime_.reset();
    lmHistoryExtensionTime_.reset();
    finalizeLmTime_.reset();
    wordEndLmLookaheadTime_.reset();
    wordEndRecombinationTime_.reset();
    wordEndBeamPruningTime_.reset();
    finalizeTime_.reset();
    for (auto& stat : numWithinWordHypsAfterIntermediatePruning_) {
        stat.clear();
    }
    numInputHyps_.clear();
    numWithinWordExtensionsAfterPrePruning_.clear();
    numWithinWordHypsAfterRecombination_.clear();
    numWithinWordHypsAfterPruning_.clear();
    numWordEndExtensionsBeforePruning_.clear();
    numWordEndHypsAfterScorePruning_.clear();
    numWordEndHypsAfterRecombination_.clear();
    numWordEndHypsAfterBeamPruning_.clear();
    numActiveHyps_.clear();
    numActiveTrees_.clear();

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
    beam_.front().currentState = network_->rootState;
    beam_.front().lmHistory    = languageModel_->startHistory();

    if (enableLmLookahead_) {
        beam_.front().lookaheadHistory = lookaheadLm_->startHistory();
    }

    currentSearchStep_  = 0ul;
    stepStatisticsOpen_ = false;
    finishedSegment_    = false;

    initializationTime_.stop();
    if (segment != nullptr) {
        languageModel_->setSegment(segment);
        // Only set the segment if the lookahead LM is configured separately
        // Otherwise the segment counter is increased
        if (enableLmLookahead_ and separateLookaheadLm_) {
            lookaheadLm_->setSegment(segment);
        }
        for (auto& hyp : beam_) {
            hyp.lmHistory = languageModel_->startHistory();
            if (enableLmLookahead_) {
                // Re-fetched after `setSegment` for the same reason as `lmHistory`: the start
                // history of a segment-conditioned LM is only valid for the current segment.
                hyp.lookaheadHistory = lookaheadLm_->startHistory();
            }
        }
    }

    openSearchSteps();
    return Core::Status();
}

Core::Status TreeTimesyncBeamSearch::finishSegment() {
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

Core::Status TreeTimesyncBeamSearch::putFeature(Nn::DataView const& feature) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInput(feature);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Status TreeTimesyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInputs(features, nTimesteps);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    return Core::Status();
}

Core::Ref<const Traceback> TreeTimesyncBeamSearch::getCurrentBestTraceback() const {
    return getBestHypothesis().trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> TreeTimesyncBeamSearch::getCurrentBestWordLattice() const {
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

Core::Ref<const LatticeTrace> TreeTimesyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getBestHypothesis().trace;
}

Core::Ref<const LatticeTrace> TreeTimesyncBeamSearch::getCommonPrefix() const {
    std::vector<Core::Ref<LatticeTrace>> traces(beam_.size());
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        traces[hypIndex] = beam_[hypIndex].trace;
    }

    // The head trace of a hypothesis is its last word end, which is never replaced
    auto prefix = commonPrefixCache_.commonPrefix(traces, true);
    if (not prefix) {
        warning("Common prefix of all traces is a sentinel value");
    }

    return prefix;
}

Core::Expected<bool> TreeTimesyncBeamSearch::decodeStep() {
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

    buildWithinWordHypsTime_.start();
    auto status = buildNewBeamFromExtensions();
    buildWithinWordHypsTime_.stop();
    if (not status.ok()) {
        closeStepStatistics();
        recognitionTime_.stop();
        return std::unexpected(closeSearchStepsOnError(status));
    }

    // Recombine hypotheses at the same state with the same scoring context and LM history
    recombinationTime_.start();
    recombination(newBeam_, false);
    recombinationTime_.stop();
    numWithinWordHypsAfterRecombination_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-within-word-hyps-after-recombination", newBeam_.size());
    }

    beamPruningTime_.start();
    scorePruning(newBeam_, Core::Type<Score>::max, maxBeamSizes_[labelScorers_.size() - 1]);
    beamPruningTime_.stop();
    numWithinWordHypsAfterPruning_ += newBeam_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-within-word-hyps-after-pruning", newBeam_.size()) + Core::XmlAttribute("scorer", labelScorers_.size());
    }

    wordEndExpansionTime_.start();
    status = expandAndPruneWordEndHypotheses();
    wordEndExpansionTime_.stop();
    if (not status.ok()) {
        closeStepStatistics();
        recognitionTime_.stop();
        return std::unexpected(closeSearchStepsOnError(status));
    }

    beam_.swap(newBeam_);
    beam_.insert(beam_.end(), wordEndHypotheses_.begin(), wordEndHypotheses_.end());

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

TreeTimesyncBeamSearch::LabelHypothesis const& TreeTimesyncBeamSearch::getBestHypothesis() const {
    verify(not beam_.empty());

    return *std::min_element(beam_.begin(), beam_.end());
}

TreeTimesyncBeamSearch::LabelHypothesis const& TreeTimesyncBeamSearch::getWorstHypothesis() const {
    verify(not beam_.empty());

    return *std::max_element(beam_.begin(), beam_.end());
}

void TreeTimesyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }

    if (enableLmLookahead_) {
        lmLookahead_->logStatistics();
    }
}

void TreeTimesyncBeamSearch::logOwnStatistics() const {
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
        statisticsChannel_ << Core::XmlOpen("score-readout-time") + Core::XmlAttribute("total", scoreReadoutTimes_[i].elapsedMilliseconds());
        if (i == 0ul) {
            // Only the first scorer's readout creates the extensions and scores their lookahead
            statisticsChannel_ << Core::XmlFull("lm-lookahead-time", withinWordLmLookaheadTime_.elapsedMilliseconds());
        }
        statisticsChannel_ << Core::XmlClose("score-readout-time");
        statisticsChannel_ << Core::XmlFull("intermediate-pruning-time", intermediatePruningTimes_[i].elapsedMilliseconds());
        statisticsChannel_ << Core::XmlClose("score-and-prune-extensions-time");
    }
    statisticsChannel_ << Core::XmlFull("build-within-word-hyps-time", buildWithinWordHypsTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-expansion-time") + Core::XmlAttribute("total", wordEndExpansionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-extension-time") + Core::XmlAttribute("total", wordEndExtensionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-time", wordEndExtensionLmTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("word-end-extension-time");
    statisticsChannel_ << Core::XmlFull("word-end-score-pruning-time", wordEndScorePruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-hyp-building-time") + Core::XmlAttribute("total", wordEndHypBuildingTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-history-extension-time", lmHistoryExtensionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-lookahead-time", wordEndLmLookaheadTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("word-end-hyp-building-time");
    statisticsChannel_ << Core::XmlFull("word-end-recombination-time", wordEndRecombinationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("word-end-beam-pruning-time", wordEndBeamPruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("word-end-expansion-time");
    statisticsChannel_ << Core::XmlFull("recombination-time", recombinationTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("beam-pruning-time", beamPruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("recognition-time");
    statisticsChannel_ << Core::XmlOpen("finalize-time") + Core::XmlAttribute("total", finalizeTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("scoring-time", finalizeScoringTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-time", finalizeLmTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("finalize-time");
    statisticsChannel_ << Core::XmlClose("timing-statistics");
    statisticsChannel_ << Core::XmlOpen("search-statistics");
    numInputHyps_.write(statisticsChannel_);
    numWithinWordExtensionsAfterPrePruning_.write(statisticsChannel_);
    for (size_t i = 0ul; i < numWithinWordHypsAfterIntermediatePruning_.size(); ++i) {
        numWithinWordHypsAfterIntermediatePruning_[i].write(statisticsChannel_, {Core::XmlAttribute("scorer", i + 1)});
    }
    numWithinWordHypsAfterRecombination_.write(statisticsChannel_);
    numWithinWordHypsAfterPruning_.write(statisticsChannel_);
    numWordEndExtensionsBeforePruning_.write(statisticsChannel_);
    numWordEndHypsAfterScorePruning_.write(statisticsChannel_);
    numWordEndHypsAfterRecombination_.write(statisticsChannel_);
    numWordEndHypsAfterBeamPruning_.write(statisticsChannel_);
    numActiveHyps_.write(statisticsChannel_);
    numActiveTrees_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Nn::TransitionType TreeTimesyncBeamSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel, bool isSameState) const {
    bool prevIsBlank = (useBlank_ and prevLabel == blankLabelIndex_);
    bool nextIsBlank = (useBlank_ and nextLabel == blankLabelIndex_);

    bool prevIsSilence = (useSilence_ and prevLabel == silenceLabelIndex_);
    bool nextIsSilence = (useSilence_ and nextLabel == silenceLabelIndex_);

    bool prevIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), prevLabel);
    bool nextIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), nextLabel);

    if (isSameState) {
        if (prevIsBlank) {
            return Nn::TransitionType::BLANK_LOOP;
        }
        if (prevIsSilence) {
            return Nn::TransitionType::SILENCE_LOOP;
        }
        else if (collapseRepeatedLabels_) {
            return prevIsNonWord ? Nn::TransitionType::NONWORD_LOOP : Nn::TransitionType::LABEL_LOOP;
        }
    }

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
            return Nn::TransitionType::NONWORD_TO_NONWORD;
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
        else {
            // Assume that we can only have a label-loop if the state in the search tree didn't change
            return Nn::TransitionType::LABEL_TO_LABEL;
        }
    }
}

template<typename Element>
void TreeTimesyncBeamSearch::scorePruning(std::vector<Element>& hypotheses, Score relativeThreshold, size_t maxBeamSize) {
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

void TreeTimesyncBeamSearch::recombination(std::vector<TreeTimesyncBeamSearch::LabelHypothesis>& hypotheses, bool createTraceSiblings) {
    if (not recombinationEnabled_) {
        return;
    }

    // Represents a unique combination of StateId, ScoringContext and LmHistory
    struct RecombinationContext {
        StateId                            state;
        std::vector<Nn::ScoringContextRef> scoringContexts;
        Lm::History                        lmHistory;

        RecombinationContext(LabelHypothesis const& hyp)
                : state(hyp.currentState), scoringContexts(hyp.scoringContexts), lmHistory(hyp.lmHistory) {}

        bool operator==(const RecombinationContext& other) const {
            if (state != other.state) {
                return false;
            }
            if (lmHistory != other.lmHistory) {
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
        size_t operator()(const RecombinationContext& context) const {
            size_t hash = Core::combineHashes(context.state, Lm::History::Hash{}(context.lmHistory));
            for (auto const& scoringContext : context.scoringContexts) {
                hash = Core::combineHashes(hash, Nn::ScoringContextHash{}(scoringContext));
            }
            return hash;
        }
    };

    tempHypotheses_.clear();
    // Reserve capacity because future reallocations would break the raw pointer we are storing later
    tempHypotheses_.reserve(hypotheses.size());
    // Map each unique combination of StateId, ScoringContext and LmHistory in newHypotheses to its hypothesis
    std::unordered_map<RecombinationContext, LabelHypothesis*, RecombinationContextHash> seenCombinations;
    for (auto const& hyp : hypotheses) {
        // Use try_emplace to check if the combination already exists and create a new entry if not at the same time
        auto [it, inserted] = seenCombinations.try_emplace({hyp}, nullptr);

        if (inserted) {
            // First time seeing this combination so move it over to `newHypotheses`
            tempHypotheses_.push_back(std::move(hyp));
            it->second = &tempHypotheses_.back();
        }
        else {
            if (network_->isRoot(hyp.currentState)) {
                verify(not hyp.trace->sibling);
            }

            auto* existingHyp = it->second;
            if (hyp.score - hyp.lookaheadScore < existingHyp->score - existingHyp->lookaheadScore) {
                // New hyp is better
                if (createTraceSiblings) {
                    hyp.trace->sibling = existingHyp->trace;
                }
                // Replace in `newHypotheses`
                *existingHyp = std::move(hyp);  // Overwrite in-place
            }
            else if (createTraceSiblings) {
                // New hyp is worse -> add to existing one as sibling if we are at a word end
                hyp.trace->sibling          = existingHyp->trace->sibling;
                existingHyp->trace->sibling = hyp.trace;
            }
        }
    }

    hypotheses.swap(tempHypotheses_);
}

Core::Expected<bool> TreeTimesyncBeamSearch::scoreAndPruneExtensions() {
    /*
     * Collect all possible extensions for all hypotheses in the beam.
     * We build a list of all scoring contexts that need to be passed to the LabelScorer for scoring scored inside `scoringContexts_`.
     * `hypIndexToContextIndexMap_` stores the mapping, i.e. beam_[i].scoringContext = scoringContexts_[hypIndexToScoringContextMap_[i]].
     * In the first iteration, this is just an identity mapping, i.e. hypIndexToContextIndexMap_[i] = i. For each
     * subsequent scorer the list is rebuilt by `prepareNextScoringContexts`.
     */
    withinWordExtensions_.clear();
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
                createWithinWordExtensions(scoreAccessors, scoreSpans, scoreTimes);
            }
            else {
                updateWithinWordExtensionScores(scorerIdx, scoreAccessors, scoreSpans, scoreTimes);
            }
        }

        if (withinWordExtensions_.empty()) {
            return false;
        }

        if (scorerIdx == 0ul) {
            // Counted only now, so that a step which can't be scored yet leaves no trace in the
            // statistics and doesn't claim a step number
            openStepStatistics();
            numInputHyps_ += numScoredHyps;
            numWithinWordExtensionsAfterPrePruning_ += withinWordExtensions_.size();
            if (stepwiseStatisticsChannel_.isOpen()) {
                stepwiseStatisticsChannel_ << Core::XmlFull("num-input-hyps", numScoredHyps);
                stepwiseStatisticsChannel_ << Core::XmlFull("num-within-word-extensions-after-pre-pruning", withinWordExtensions_.size());
            }
        }

        /*
         * Prune set of possible within-word extensions by max beam size and possibly also by score,
         * then prepare the scoring contexts for the next scorer.
         */
        Core::StopWatch::Scope pruningTimer(intermediatePruningTimes_[scorerIdx]);
        scorePruning(withinWordExtensions_, scoreThresholds_[scorerIdx], isLastScorer ? withinWordExtensions_.size() : maxBeamSizes_[scorerIdx]);
        numWithinWordHypsAfterIntermediatePruning_[scorerIdx] += withinWordExtensions_.size();
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-within-word-hyps-after-intermediate-pruning", withinWordExtensions_.size()) + Core::XmlAttribute("scorer", scorerIdx + 1);
        }
        if (withinWordExtensions_.empty()) {
            return false;
        }

        if (not isLastScorer) {
            prepareNextScoringContexts(scorerIdx);
        }
    }

    return not withinWordExtensions_.empty();
}

void TreeTimesyncBeamSearch::readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const {
    scoreSpans.assign(scoreAccessors.size(), std::nullopt);
    scoreTimes.assign(scoreAccessors.size(), 0);

    for (size_t accessorIdx = 0ul; accessorIdx < scoreAccessors.size(); ++accessorIdx) {
        if (scoreAccessors[accessorIdx]) {
            scoreSpans[accessorIdx] = (*scoreAccessors[accessorIdx])->getScores();
            scoreTimes[accessorIdx] = (*scoreAccessors[accessorIdx])->getTime();
        }
    }
}

void TreeTimesyncBeamSearch::createWithinWordExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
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

        // Iterate over the successors of this hypothesis' current state in the tree
        for (size_t i = stateSuccessorsOffset_[hyp.currentState]; i < stateSuccessorsOffset_[hyp.currentState + 1]; ++i) {
            const StateId  successorState = stateSuccessors_[i];
            Nn::LabelIndex tokenIdx       = network_->structure.state(successorState).stateDesc.acousticModel;
            // If we collapse repeated labels, a new word should not start with the same token as the previous word ended (except for blank or silence)
            if (collapseRepeatedLabels_ and
                network_->isRoot(hyp.currentState) and
                tokenIdx == hyp.currentToken and
                (not useBlank_ or tokenIdx != blankLabelIndex_) and
                (not useSilence_ or tokenIdx != silenceLabelIndex_)) {
                continue;
            }
            // Right after a blank exit, don't start a new blank lemma, so each sequence of blank frames is a single
            // blank segment. Consecutive blank frames between words are only possible via a self-loop of the
            // blank-lemma state (see `AbstractTreeBuilder`).
            if (useBlank_ and
                network_->isRoot(hyp.currentState) and
                hyp.currentToken == blankLabelIndex_ and
                tokenIdx == blankLabelIndex_) {
                continue;
            }
            auto transitionType = inferTransitionType(hyp.currentToken, tokenIdx, hyp.currentState == successorState);
            auto extScore       = hyp.score;
            auto extTime        = hyp.timeframe;
            if (labelScorer->scoresTransition(transitionType)) {
                extScore += Nn::lookupScore(scoreSpan, *scoreAccessor, transitionType, tokenIdx);
                extTime = std::max(extTime, scoreTime);
            }

            // Pre-prune based on score before creating extension instance and appending to list
            if (scoreThresholds_.front() != Core::Type<Score>::max and extScore > currentBestScore + scoreThresholds_.front()) {
                continue;
            }
            currentBestScore = std::min(currentBestScore, extScore);
            withinWordExtensions_.push_back(
                    {.nextToken        = tokenIdx,
                     .nextState        = successorState,
                     .timeframe        = extTime,
                     .score            = extScore,
                     .lookaheadScore   = 0,
                     .lookahead        = {},
                     .lookaheadBackOff = 0,
                     .transitionType   = transitionType,
                     .baseHypIndex     = hypIndex});

            // Add the LM lookahead score to the extensions' scores for pruning
            if (enableLmLookahead_) {
                withinWordLmLookaheadTime_.start();
                auto lookaheadScore                         = getLmLookaheadScore(withinWordExtensions_.back());
                withinWordExtensions_.back().lookaheadScore = lookaheadScore;
                withinWordExtensions_.back().score += lookaheadScore;
                withinWordLmLookaheadTime_.stop();
            }
        }
    }
}

void TreeTimesyncBeamSearch::updateWithinWordExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    auto const& labelScorer = labelScorers_[scorerIdx];

    for (auto& ext : withinWordExtensions_) {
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

void TreeTimesyncBeamSearch::prepareNextScoringContexts(size_t scorerIdx) {
    // Some scoring contexts from the current scorer may not have survived pruning, so the list is
    // rebuilt. Use -1 as placeholder to signify that this hyp was not visited yet.
    scoringContexts_.clear();
    hypIndexToContextIndexMap_.assign(beam_.size(), -1);
    for (auto const& ext : withinWordExtensions_) {
        if (hypIndexToContextIndexMap_[ext.baseHypIndex] == -1) {
            hypIndexToContextIndexMap_[ext.baseHypIndex] = scoringContexts_.size();
            scoringContexts_.push_back(beam_[ext.baseHypIndex].scoringContexts[scorerIdx + 1]);
        }
    }
}

Core::Status TreeTimesyncBeamSearch::buildNewBeamFromExtensions() {
    newBeam_.clear();
    for (auto const& extension : withinWordExtensions_) {
        auto const& baseHyp = beam_[extension.baseHypIndex];

        std::vector<Nn::ScoringContextRef> newScoringContexts;
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            newScoringContexts.push_back(TRY(labelScorers_[scorerIdx]->extendedScoringContext(baseHyp.scoringContexts[scorerIdx], extension.nextToken, extension.transitionType)));
        }

        newBeam_.push_back({baseHyp, extension, newScoringContexts});
    }
    return Core::Status();
}

Core::Status TreeTimesyncBeamSearch::expandAndPruneWordEndHypotheses() {
    /*
     * Expand hypotheses to word-end hypotheses and incorporate the language model
     */
    wordEndExtensionTime_.start();
    auto status = createWordEndExtensions();
    wordEndExtensionTime_.stop();
    if (not status.ok()) {
        return status;
    }

    numWordEndExtensionsBeforePruning_ += wordEndExtensions_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-word-end-extensions-before-pruning", wordEndExtensions_.size());
    }

    /*
     * Prune set of word-end extensions by score.
     */
    wordEndScorePruningTime_.start();
    scorePruning(wordEndExtensions_, wordEndScoreThreshold_, wordEndExtensions_.size());
    wordEndScorePruningTime_.stop();
    numWordEndHypsAfterScorePruning_ += wordEndExtensions_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-word-end-hyps-after-score-pruning", wordEndExtensions_.size());
    }

    wordEndHypBuildingTime_.start();
    buildWordEndHypotheses();
    wordEndHypBuildingTime_.stop();

    wordEndRecombinationTime_.start();
    recombination(wordEndHypotheses_, true);
    wordEndRecombinationTime_.stop();
    numWordEndHypsAfterRecombination_ += wordEndHypotheses_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-word-end-hyps-after-recombination", wordEndHypotheses_.size());
    }

    // Prune set of word-end hypotheses by max beam size.
    wordEndBeamPruningTime_.start();
    scorePruning(wordEndHypotheses_, Core::Type<Score>::max, maxWordEndBeamSize_);
    wordEndBeamPruningTime_.stop();
    numWordEndHypsAfterBeamPruning_ += wordEndHypotheses_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-word-end-hyps-after-beam-pruning", wordEndHypotheses_.size());
    }
    return Core::Status();
}

Core::Status TreeTimesyncBeamSearch::createWordEndExtensions() {
    wordEndExtensions_.clear();

    for (size_t hypIndex = 0ul; hypIndex < newBeam_.size(); ++hypIndex) {
        auto& hyp = newBeam_[hypIndex];

        if (enableLmLookahead_) {
            // Subtract the LM lookahead score again
            hyp.score -= hyp.lookaheadScore;
            hyp.lookaheadScore = 0.0;
        }

        // All exits below share this hypothesis' scoring contexts, so each accessor is fetched
        // only once. A scorer that is not ready to score leaves its slot empty and is retried.
        wordEndScoreAccessors_.assign(labelScorers_.size(), Nn::ScoreAccessorRef());

        // Create one word-end hypothesis for each exit
        for (size_t i = stateExitsOffset_[hyp.currentState]; i < stateExitsOffset_[hyp.currentState + 1]; ++i) {
            const PersistentStateTree::Exit exit      = stateExits_[i];
            auto const*                     lemmaPron = lexicon_->lemmaPronunciation(exit.pronunciation);
            auto const*                     lemma     = lemmaPron->lemma();

            // The last token is only appended to the LM history after pruning
            Lm::History lmPrefixHistory;
            wordEndExtensionLmTime_.start();
            Score lmScore = languageModel_->scoreTokenSequence(hyp.lmHistory, lemma->syntacticTokenSequence(), lmPrefixHistory);
            wordEndExtensionLmTime_.stop();

            Nn::TransitionType wordEndTransitionType = Nn::TransitionType::WORD_EXIT;
            if (lemma == blankLemma_) {
                wordEndTransitionType = Nn::TransitionType::BLANK_EXIT;
            }
            else if (lemma == silenceLemma_) {
                wordEndTransitionType = Nn::TransitionType::SILENCE_EXIT;
            }
            else if (nonWordLemmas_.contains(lemma)) {
                wordEndTransitionType = Nn::TransitionType::NONWORD_EXIT;
            }

            Score penalty = 0.0;
            for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
                if (not labelScorers_[scorerIdx]->scoresTransition(wordEndTransitionType)) {
                    continue;
                }
                auto& scoreAccessor = wordEndScoreAccessors_[scorerIdx];
                if (not scoreAccessor) {
                    std::optional<Nn::ScoreAccessorRef> fetched = TRY(labelScorers_[scorerIdx]->getScoreAccessor(hyp.scoringContexts[scorerIdx]));
                    if (not fetched) {
                        continue;
                    }
                    scoreAccessor = *fetched;
                }
                penalty += scoreAccessor->getScore(wordEndTransitionType);
            }

            wordEndExtensions_.push_back({
                    .pron            = lemmaPron,
                    .rootState       = exit.transitState,
                    .score           = hyp.score + lmScore + penalty,
                    .transitionType  = wordEndTransitionType,
                    .baseHypIndex    = hypIndex,
                    .lmPrefixHistory = lmPrefixHistory,
            });
        }
    }
    return Core::Status();
}

void TreeTimesyncBeamSearch::buildWordEndHypotheses() {
    // Create new word-end label hypotheses from word-end extension candidates, update the LM history and prepare the new lookahead if its history has changed
    wordEndHypotheses_.clear();

    for (auto const& extension : wordEndExtensions_) {
        auto const& baseHyp = newBeam_[extension.baseHypIndex];

        // The preceding syntactic tokens have already been appended during scoring
        auto        newLmHistory = extension.lmPrefixHistory;
        auto const& sts          = extension.pron->lemma()->syntacticTokenSequence();
        if (sts.size() != 0) {
            lmHistoryExtensionTime_.start();
            newLmHistory = languageModel_->extendedHistory(newLmHistory, sts[sts.size() - 1]);
            lmHistoryExtensionTime_.stop();
        }

        LanguageModelLookahead::ContextLookaheadReference newLookahead        = baseHyp.lookahead;
        Lm::History                                       newLookaheadHistory = baseHyp.lookaheadHistory;
        Score                                             newLookaheadBackOff = baseHyp.lookaheadBackOff;

        if (enableLmLookahead_) {
            wordEndLmLookaheadTime_.start();
            Lm::extendHistoryByLemma(lookaheadLm_, extension.pron->lemma(), newLookaheadHistory);

            if (!(newLookaheadHistory == baseHyp.lookaheadHistory)) {
                // The lookahead context changed, so a table the base may have backed off to no
                // longer applies: start the new word from the table for the new context.
                getLmLookahead(newLookahead, newLookaheadHistory);
                newLookaheadBackOff = 0.0;
            }
            wordEndLmLookaheadTime_.stop();
        }

        wordEndHypotheses_.push_back({baseHyp, extension, newLmHistory, newLookahead, newLookaheadHistory, newLookaheadBackOff});
    }
}

void TreeTimesyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void TreeTimesyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void TreeTimesyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void TreeTimesyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status TreeTimesyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

template void TreeTimesyncBeamSearch::scorePruning<TreeTimesyncBeamSearch::WithinWordExtensionCandidate>(std::vector<TreeTimesyncBeamSearch::WithinWordExtensionCandidate>&, Score, size_t);
template void TreeTimesyncBeamSearch::scorePruning<TreeTimesyncBeamSearch::WordEndExtensionCandidate>(std::vector<TreeTimesyncBeamSearch::WordEndExtensionCandidate>&, Score, size_t);

void TreeTimesyncBeamSearch::logStepStatistics() {
    if (debugChannel_.isOpen()) {
        std::stringstream ss;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
        }
        ss << "\n";
        debugChannel_ << ss.str();
    }

    // Counting the distinct LM histories is only needed for the statistics themselves
    if (statisticsChannel_.isOpen() or stepwiseStatisticsChannel_.isOpen()) {
        activeTreeHistories_.clear();
        for (auto const& hyp : beam_) {
            if (std::find(activeTreeHistories_.begin(), activeTreeHistories_.end(), hyp.lmHistory) == activeTreeHistories_.end()) {
                activeTreeHistories_.push_back(hyp.lmHistory);
            }
        }
        numActiveTrees_ += activeTreeHistories_.size();
    }

    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("active-hyps", beam_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("num-active-trees", activeTreeHistories_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("best-hyp-score", getBestHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlFull("worst-hyp-score", getWorstHypothesis().score);
    }

    closeStepStatistics();
}

void TreeTimesyncBeamSearch::getLmLookahead(LanguageModelLookahead::ContextLookaheadReference& lookahead, Lm::History history) {
    lookahead = lmLookahead_->getLookahead(history);
    lmLookahead_->fill(lookahead, sparseLmLookahead_);
}

Score TreeTimesyncBeamSearch::getLmLookaheadScore(TreeTimesyncBeamSearch::WithinWordExtensionCandidate& extension) {
    // The resolved table/back-off belong to `extension.nextState`, not the base hypothesis, so
    // they're stored on the candidate rather than written back to `baseHyp`
    auto const& baseHyp = beam_[extension.baseHypIndex];

    extension.lookahead        = baseHyp.lookahead;
    extension.lookaheadBackOff = baseHyp.lookaheadBackOff;
    if (!extension.lookahead) {
        getLmLookahead(extension.lookahead, baseHyp.lookaheadHistory);
        extension.lookaheadBackOff = 0.0;
    }

    Score lookaheadScore = 0;
    bool  scoreFound     = false;
    do {
        if (extension.lookahead->isSparse()) {  // Sparse lookahead
            auto lookaheadHash = lmLookahead_->lookaheadHash(extension.nextState);
            scoreFound         = extension.lookahead->getScoreForLookAheadHashSparse(lookaheadHash, lookaheadScore);
        }
        else {  // Non-sparse lookahead
            auto lookaheadId = lmLookahead_->lookaheadId(extension.nextState);
            lookaheadScore   = extension.lookahead->scoreForLookAheadIdNormal(lookaheadId);
            scoreFound       = true;
        }

        if (!scoreFound) {  // No lookahead table entry, use back-off
            const Lm::BackingOffLm* lm = dynamic_cast<const Lm::BackingOffLm*>(lookaheadLm_->unscaled().get());
            // Accumulated separately from lookaheadScore, since a successful lookup assigns rather than adds to it
            extension.lookaheadBackOff += extension.lookahead->backOffScore();
            // Reduce the active table's history (not the base hypothesis' one, which may differ
            // under history-limit) to avoid re-selecting the same table and double-charging its back-off
            Lm::History tableHistory   = extension.lookahead->history();
            u32         lengthLimit    = std::max(lm->historyLength(tableHistory), 1u) - 1u;
            auto        reducedHistory = lm->reducedHistory(tableHistory, lengthLimit);
            if (reducedHistory == tableHistory) {
                // Additional fail-safe for the loop. If we cannot reduce the history further we abort.
                break;
            }
            getLmLookahead(extension.lookahead, reducedHistory);
        }
    } while (!scoreFound);

    return lookaheadScore + extension.lookaheadBackOff;
}

void TreeTimesyncBeamSearch::createSuccessorLookups() {
    size_t numStates = network_->structure.stateCount();

    stateSuccessorsOffset_.assign(numStates + 1, 0);
    stateExitsOffset_.assign(numStates + 1, 0);

    for (u32 state = 1; state < numStates; ++state) {
        // The offset for the next state is the current size of the data vectors
        stateSuccessorsOffset_[state] = stateSuccessors_.size();
        stateExitsOffset_[state]      = stateExits_.size();

        // Add successor/exit data to contiguous vectors
        for (HMMStateNetwork::SuccessorIterator it = network_->structure.successors(state); it; ++it) {
            if (not it.isLabel()) {
                stateSuccessors_.push_back(*it);
            }
            else {
                auto const& exit = network_->exits[it.label()];
                stateExits_.push_back(exit);
                auto const* lemma = lexicon_->lemmaPronunciation(exit.pronunciation)->lemma();
                if (lemma == blankLemma_ or lemma == silenceLemma_) {
                    pauseLemmaStates_[state] = lemma;
                }
            }
        }
    }
    stateSuccessorsOffset_[numStates] = stateSuccessors_.size();
    stateExitsOffset_[numStates]      = stateExits_.size();
}

Core::Status TreeTimesyncBeamSearch::finalizeHypotheses() {
    tempHypotheses_.clear();
    for (auto const& hyp : beam_) {
        if (network_->finalStates.contains(hyp.currentState)) {
            tempHypotheses_.push_back(hyp);
        }
    }

    if (tempHypotheses_.empty() and sentenceEndFallback_) {  // There was no valid final hypothesis in the beam
        warning("No active word-end hypothesis at segment end.");
        log() << "Use sentence-end fallback";
        // The trace of the unfinished word keeps an empty pronunciation
        tempHypotheses_ = beam_;
    }

    if (not tempHypotheses_.empty()) {
        withinWordExtensions_.clear();
        for (size_t hypIndex = 0ul; hypIndex < tempHypotheses_.size(); ++hypIndex) {
            auto& hyp = tempHypotheses_[hypIndex];
            withinWordExtensions_.push_back(
                    {.nextToken        = sentenceEndLabelIndex_,
                     .nextState        = hyp.currentState,
                     .timeframe        = hyp.trace->time,
                     .score            = hyp.score,
                     .lookaheadScore   = 0,
                     .lookahead        = {},
                     .lookaheadBackOff = 0,
                     .transitionType   = Nn::TransitionType::SENTENCE_END,
                     .baseHypIndex     = hypIndex});
        }

        // Score sentence-end with all label scorers
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            if (not labelScorers_[scorerIdx]->scoresTransition(Nn::TransitionType::SENTENCE_END)) {
                continue;
            }

            scoringContexts_.clear();
            for (auto const& hyp : tempHypotheses_) {
                scoringContexts_.push_back(hyp.scoringContexts[scorerIdx]);
            }

            std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors;
            {
                Core::StopWatch::Scope scoringTimer(finalizeScoringTime_);
                scoreAccessors = TRY(labelScorers_[scorerIdx]->getScoreAccessors(scoringContexts_));
            }
            std::vector<std::optional<Nn::ScoreSpan>> scoreSpans(scoreAccessors.size(), std::nullopt);
            std::vector<Nn::TimeframeIndex>           scoreTimes(scoreAccessors.size(), 0);
            for (size_t accessorIdx = 0ul; accessorIdx < scoreAccessors.size(); ++accessorIdx) {
                if (scoreAccessors[accessorIdx]) {
                    scoreSpans[accessorIdx] = (*scoreAccessors[accessorIdx])->getScores();
                    scoreTimes[accessorIdx] = (*scoreAccessors[accessorIdx])->getTime();
                }
            }

            for (size_t extensionIdx = 0ul; extensionIdx < withinWordExtensions_.size(); ++extensionIdx) {
                if (not scoreAccessors[extensionIdx]) {
                    continue;
                }
                auto& ext = withinWordExtensions_[extensionIdx];
                ext.score += Nn::lookupScore(scoreSpans[extensionIdx], *scoreAccessors[extensionIdx], ext.transitionType, sentenceEndLabelIndex_);
                ext.timeframe = std::max(ext.timeframe, scoreTimes[extensionIdx]);
            }
        }

        newBeam_.clear();
        for (size_t extensionIdx = 0ul; extensionIdx < withinWordExtensions_.size(); ++extensionIdx) {
            auto&       ext     = withinWordExtensions_[extensionIdx];
            auto const& baseHyp = tempHypotheses_[ext.baseHypIndex];
            // The scoring context is not updated as no further scoring is done afterwards
            newBeam_.push_back({baseHyp, ext, baseHyp.scoringContexts});
        }

        wordEndExtensions_.clear();
        for (size_t hypIndex = 0ul; hypIndex < newBeam_.size(); ++hypIndex) {
            auto& hyp = newBeam_[hypIndex];
            // Add the LM's sentence-end score
            // The LM history is not updated as this is the last LM scoring step
            finalizeLmTime_.start();
            Lm::Score sentenceEndScore = languageModel_->sentenceEndScore(hyp.lmHistory);
            finalizeLmTime_.stop();
            wordEndExtensions_.push_back({
                    .pron           = sentenceEndLemma_->pronunciations().first,
                    .rootState      = hyp.currentState,
                    .score          = hyp.score + sentenceEndScore,
                    .transitionType = Nn::TransitionType::SENTENCE_END,
                    .baseHypIndex   = hypIndex,
            });
        }

        tempHypotheses_.clear();
        for (size_t extensionIdx = 0ul; extensionIdx < wordEndExtensions_.size(); ++extensionIdx) {
            auto&       ext     = wordEndExtensions_[extensionIdx];
            auto const& baseHyp = newBeam_[ext.baseHypIndex];
            tempHypotheses_.push_back({baseHyp, ext, baseHyp.lmHistory, baseHyp.lookahead, baseHyp.lookaheadHistory, baseHyp.lookaheadBackOff});
        }
    }
    else {  // No valid final hypotheses and no sentence-end fallback
        // Construct an empty hypothesis with a lattice containing only one empty pronunciation from start to end
        tempHypotheses_.push_back(LabelHypothesis());
        tempHypotheses_.front().trace->time          = beam_.front().trace->time;  // Retrieve the timeframe from any hyp in the old beam
        tempHypotheses_.front().trace->pronunciation = nullptr;
        tempHypotheses_.front().trace->predecessor   = Core::ref(new LatticeTrace(0, {0, 0}, {}));
    }

    beam_.swap(tempHypotheses_);

    numActiveHyps_ += beam_.size();

    // Log statistics about the final beam
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("final-beam-stats");
        stepwiseStatisticsChannel_ << Core::XmlFull("active-hyps", beam_.size());
        stepwiseStatisticsChannel_ << Core::XmlFull("best-hyp-score", getBestHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlFull("worst-hyp-score", getWorstHypothesis().score);
        stepwiseStatisticsChannel_ << Core::XmlClose("final-beam-stats");
    }

    if (debugChannel_.isOpen()) {
        std::stringstream ss;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
        }
        ss << "\n";
        debugChannel_ << ss.str();
    }
    return Core::Status();
}

void TreeTimesyncBeamSearch::maximumStableDelayPruning() {
    // Count decoded frames rather than search steps, which also include vertical transitions. `timeframe` is the frame
    // of the hypothesis' last label, so one more frame has been decoded.
    size_t numFrames = 0ul;
    for (auto const& hyp : beam_) {
        numFrames = std::max<size_t>(numFrames, hyp.timeframe + 1);
    }
    if (numFrames + 1 <= maximumStableDelay_) {
        return;
    }

    auto cutoff = numFrames + 1 - maximumStableDelay_;

    std::vector<StableDelayPruning::Hypothesis> hyps;
    hyps.reserve(beam_.size());
    for (auto& hyp : beam_) {
        auto it = pauseLemmaStates_.find(hyp.currentState);
        hyps.push_back({&hyp.trace, false, it != pauseLemmaStates_.end() ? it->second : nullptr, hyp.score});
    }

    StableDelayPruning pruning(cutoff, [this](Bliss::Lemma const* lemma) {
        return lemma and (lemma == blankLemma_ or lemma == silenceLemma_);
    });
    std::vector<bool>  keep;
    if (not pruning.apply(hyps, keep)) {
        warning() << "Most recent word in best hypothesis is before cutoff point for maximum-stable-delay-pruning so the limit will be surpassed";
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
