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

#include "TreeLabelsyncBeamSearch.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <strings.h>

#include <Am/ClassicStateModel.hh>
#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Lattice/LatticeAdaptor.hh>
#include <Math/Utilities.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/Module.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>

namespace Search {

namespace {

enum RecombinationMode {
    RecombinationModeOff,
    RecombinationModeOn,
};

enum PruningStrategyType {
    PruningStrategyJoint,
    PruningStrategySeparate,
};

}  // namespace

/*
 * =======================
 * === LabelHypothesis ===
 * =======================
 */

TreeLabelsyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          currentState(invalidTreeNodeIndex),
          lmHistory(),
          timeframe(0),
          length(0),
          score(0.0),
          scaledScore(0.0),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {}))),
          isActive(true)
#ifdef SEARCHV2_DEBUG
          ,
          tokenSequence(),
          tokenScoreDeltas(),
          tokenTimeframes()
#endif
{
}

TreeLabelsyncBeamSearch::LabelHypothesis::LabelHypothesis(
        TreeLabelsyncBeamSearch::LabelHypothesis const&              base,
        TreeLabelsyncBeamSearch::WithinWordExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                    newScoringContexts,
        float                                                        lengthNormScale)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          currentState(extension.nextState),
          lmHistory(base.lmHistory),
          timeframe(extension.timeframe),
          length(base.length + 1),
          score(extension.score),
          scaledScore(score / std::pow(length, lengthNormScale)),
          trace(base.trace),
          isActive(extension.transitionType != Nn::TransitionType::SENTENCE_END)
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

TreeLabelsyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LabelHypothesis const&                                    base,
        TreeLabelsyncBeamSearch::WordEndExtensionCandidate const& extension,
        Lm::History const&                                        newLmHistory,
        float                                                     lengthNormScale)
        : scoringContexts(base.scoringContexts),
          currentToken(base.currentToken),
          currentState(extension.rootState),
          lmHistory(newLmHistory),
          timeframe(extension.timeframe),
          length(base.length),
          score(extension.score),
          scaledScore(score / std::pow(length, lengthNormScale)),
          trace(),
          isActive(base.isActive)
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

    // Create a successor trace item from base
    trace = Core::ref(new LatticeTrace(
            base.trace,
            extension.pron,
            timeframe + 1,
            {totalAmScore, totalLmScore},
            {}));
}

std::string TreeLabelsyncBeamSearch::LabelHypothesis::toString() const {
    std::stringstream ss;
    ss << "Score: " << score << ", scaled score: " << scaledScore << ", traceback: ";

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
 * =====================================
 * === TreeLabelsyncBeamSearch ==
 * =====================================
 */

const Core::ParameterIntVector TreeLabelsyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of elements in the search beam."
        " The pruning-strategy-type determines whether active and terminated hypotheses share the final limit or are limited separately."
        " Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterInt TreeLabelsyncBeamSearch::paramMaxWordEndBeamSize(
        "max-word-end-beam-size",
        "Maximum number of word-end hypotheses in the search beam. If not set, global beam pruning will be done and word-end hypotheses will not be pruned separately.",
        std::numeric_limits<int>::max(), 0);

const Core::ParameterFloatVector TreeLabelsyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune hypotheses with a score that is at least this much worse than the pruning reference."
        " In joint pruning mode, the final combined beam uses the best hypothesis as reference."
        " In separate pruning mode, active hypotheses in the final combined beam use the overall best hypothesis and terminated hypotheses use the best terminated hypothesis."
        " If length normalization is enabled, the score threshold is added to the raw score before normalization."
        " Pruning is applied after each intermediate label scorer."
        " If not set, no score pruning will be done.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterFloat TreeLabelsyncBeamSearch::paramWordEndScoreThreshold(
        "word-end-score-threshold",
        "Prune any word-end hypothesis with a score that is at least this much worse than the best word-end hypothesis. This threshold is relative to the score-threshold. \
        If not set, global score pruning will be done and word-end hypotheses will not be pruned separately.",
        Core::Type<Score>::max, 0);

const Core::ParameterInt TreeLabelsyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool TreeLabelsyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterFloat TreeLabelsyncBeamSearch::paramLengthNormScale(
        "length-norm-scale",
        "Exponent of length for the hypothesis length normalization. Scaled scores are computed as score / length^length_norm_scale.",
        0.0);

const Core::ParameterFloat TreeLabelsyncBeamSearch::paramMaxLabelsPerTimestep(
        "max-labels-per-timestep",
        "Maximum number of emitted labels per input timestep counted via `addInput`/`addInputs`."
        " The resulting limit (rounded up) is clamped to the range given by `max-labels-lower-bound` and `max-labels-upper-bound`.",
        1.0);

const Core::ParameterInt TreeLabelsyncBeamSearch::paramMaxLabelsLowerBound(
        "max-labels-lower-bound",
        "Lower bound for the maximum number of emitted labels, so that short inputs are not cut off too early."
        " Only raises the limit given by `max-labels-per-timestep`, but does not enforce a minimum output length,"
        " the search still ends as soon as all hypotheses have reached sentence-end.",
        0,
        0);

const Core::ParameterInt TreeLabelsyncBeamSearch::paramMaxLabelsUpperBound(
        "max-labels-upper-bound",
        "Upper bound for the maximum number of emitted labels, independent of the input length."
        " If it is smaller than `max-labels-lower-bound`, the upper bound takes precedence.",
        std::numeric_limits<int>::max(),
        0);

const Core::Choice TreeLabelsyncBeamSearch::choicePruningStrategyType(
        "joint", PruningStrategyJoint,
        "separate", PruningStrategySeparate,
        Core::Choice::endMark());

const Core::ParameterChoice TreeLabelsyncBeamSearch::paramPruningStrategyType(
        "pruning-strategy-type",
        &choicePruningStrategyType,
        "How active and terminated hypotheses are pruned in the final combined beam."
        " Joint mode prunes both pools together."
        " Separate mode prunes terminated hypotheses against terminated hypotheses and active hypotheses against the overall best hypothesis.",
        PruningStrategyJoint);

const Core::ParameterBool TreeLabelsyncBeamSearch::paramSentenceEndFallBack(
        "sentence-end-fall-back",
        "Allow for fallback solution if no active word-end hypothesis exists at the end of a segment.",
        true);

const Core::Choice TreeLabelsyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "on", RecombinationModeOn,
        Core::Choice::endMark());

const Core::ParameterChoice TreeLabelsyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined.",
        RecombinationModeOn);

const Core::ParameterInt TreeLabelsyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

TreeLabelsyncBeamSearch::TreeLabelsyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          maxWordEndBeamSize_(paramMaxWordEndBeamSize(config)),
          wordEndScoreThresholdFactor_(paramWordEndScoreThreshold(config)),
          wordEndScoreThreshold_(Core::Type<Score>::max),
          scoreHistogram_(paramNumHistogramBins(config)),
          activeScoreHistogram_(paramNumHistogramBins(config)),
          terminatedScoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          lengthNormScale_(paramLengthNormScale(config)),
          maxLabelsPerTimestep_(paramMaxLabelsPerTimestep(config)),
          maxLabelsLowerBound_(paramMaxLabelsLowerBound(config)),
          maxLabelsUpperBound_(paramMaxLabelsUpperBound(config)),
          blankLemma_(),
          silenceLemma_(),
          sentenceEndLemma_(),
          sentenceEndLabelIndex_(Nn::invalidLabelIndex),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
          sentenceEndFallback_(paramSentenceEndFallBack(config)),
          pruningStrategyType_(paramPruningStrategyType(config)),
          recombinationEnabled_(paramRecombinationMode(config) == RecombinationModeOn),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          labelScorers_(),
          nonWordLemmas_(),
          debugChannel_(config, "debug"),
          hypIndexToContextIndexMap_(),
          withinWordExtensions_(),
          wordEndExtensions_(),
          beam_(),
          newBeam_(),
          wordEndHypotheses_(),
          scoringContexts_(),
          tempHypotheses_(),
          currentSearchStep_(0ul),
          totalTimesteps_(0ul),
          finishedSegment_(false),
          searchStepsOpen_(false),
          initializationTime_(),
          featureProcessingTime_(),
          numInputHyps_("num-input-hyps"),
          numWithinWordExtensionsAfterPrePruning_("num-within-word-extensions-after-pre-pruning"),
          numWithinWordHypsAfterIntermediatePruning_(),
          numTerminatedHypsAfterScorePruning_("num-terminated-hyps-after-score-pruning"),
          numTerminatedHypsAfterRecombination_("num-terminated-hyps-after-recombination"),
          numTerminatedHypsAfterBeamPruning_("num-terminated-hyps-after-beam-pruning"),
          numActiveHypsAfterScorePruning_("num-active-hyps-after-score-pruning"),
          numActiveHypsAfterRecombination_("num-active-hyps-after-recombination"),
          numActiveHypsAfterBeamPruning_("num-active-hyps-after-beam-pruning"),
          numWordEndExtensionsBeforePruning_("num-word-end-extensions-before-pruning"),
          numActiveWordEndHypsAfterPruning_("num-word-end-hyps-after-pruning"),
          numActiveWordEndHypsAfterScorePruning_("num-active-word-end-hyps-after-score-pruning"),
          numActiveWordEndHypsAfterRecombination_("num-active-word-end-hyps-after-recombination"),
          numActiveWordEndHypsAfterBeamPruning_("num-active-word-end-hyps-after-beam-pruning"),
          numActiveTrees_("num-active-trees") {
    auto maxBeamSizes = paramMaxBeamSizes(config);
    maxBeamSizes_.insert(maxBeamSizes_.begin(), maxBeamSizes.begin(), maxBeamSizes.end());
    auto scoreThresholds = paramScoreThresholds(config);
    scoreThresholds_.insert(scoreThresholds_.begin(), scoreThresholds.begin(), scoreThresholds.end());
    // Fill up with default value
    for (size_t i = scoreThresholds_.size(); i < maxBeamSizes_.size(); ++i) {
        scoreThresholds_.push_back(Core::Type<Score>::max);
    }
    for (size_t i = 0; i < scoreThresholds_.size(); ++i) {
        useScorePruning_.push_back(scoreThresholds_[i] != Core::Type<Score>::max);
    }

    if (maxLabelsLowerBound_ > maxLabelsUpperBound_) {
        warning() << "max-labels-lower-bound (" << maxLabelsLowerBound_ << ") is larger than max-labels-upper-bound (" << maxLabelsUpperBound_ << "). The upper bound takes precedence";
    }

    switch (pruningStrategyType_) {
        case PruningStrategyJoint:
            break;
        case PruningStrategySeparate:
            if (lengthNormScale_ == 0.0f) {
                warning() << "pruning-strategy-type=separate with length-norm-scale=0 compares active and terminated hypotheses by raw accumulated scores. This can favor early terminated hypotheses that stay around until later.";
            }
            break;
    }
}

Speech::ModelCombination::Mode TreeLabelsyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon | Speech::ModelCombination::useAcousticModel | Speech::ModelCombination::useLanguageModel;
}

Am::AcousticModel::Mode TreeLabelsyncBeamSearch::requiredAcousticModel() const {
    return Am::AcousticModel::noEmissions;
}

bool TreeLabelsyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_       = modelCombination.lexicon();
    labelScorers_  = modelCombination.labelScorers();
    acousticModel_ = modelCombination.acousticModel();
    languageModel_ = modelCombination.languageModel();
    verify(not labelScorers_.empty());

    if (labelScorers_.size() > maxBeamSizes_.size()) {
        error() << "Number of label scorers (" << labelScorers_.size() << ") exceeds number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }
    if (labelScorers_.size() < maxBeamSizes_.size()) {
        warning() << "Number of label scorers (" << labelScorers_.size() << ") is less than number of configured max beam sizes (" << maxBeamSizes_.size() << ")";
    }
    if (labelScorers_.size() < scoreThresholds_.size()) {
        warning() << "Number of label scorers (" << labelScorers_.size() << ") is less than number of configured score thresholds (" << scoreThresholds_.size() << "); the surplus thresholds are ignored";
    }

    // The final pruning stage is indexed by the last label scorer, so make sure the pruning parameter
    // vectors are long enough even if the size mismatch reported above is configured to be ignored
    for (size_t i = maxBeamSizes_.size(); i < labelScorers_.size(); ++i) {
        maxBeamSizes_.push_back(Core::Type<size_t>::max);
    }
    for (size_t i = scoreThresholds_.size(); i < labelScorers_.size(); ++i) {
        scoreThresholds_.push_back(Core::Type<Score>::max);
        useScorePruning_.push_back(false);
    }

    // Per-scorer timers and statistics are indexed by label scorer. All statistics entries
    // share one name; the scorer is written as an attribute.
    numWithinWordHypsAfterIntermediatePruning_.resize(labelScorers_.size(), Core::Statistics<u32>("num-within-word-hyps-after-intermediate-pruning"));
    scoreAndPruneExtensionsTimes_.resize(labelScorers_.size());
    scoringTimes_.resize(labelScorers_.size());
    scoreReadoutTimes_.resize(labelScorers_.size());
    intermediatePruningTimes_.resize(labelScorers_.size());

    size_t const finalScorerIdx = labelScorers_.size() - 1;
    switch (pruningStrategyType_) {
        case PruningStrategyJoint:
            break;
        case PruningStrategySeparate:
            if (not useScorePruning_[finalScorerIdx]) {
                error() << "pruning-strategy-type=separate requires a finite final score-threshold. Otherwise, the normal stop criterion can't trigger. Use pruning-strategy-type=joint for pure max-beam-size pruning.";
            }
            break;
    }

    // The word-end threshold is configured as a factor relative to the within-word threshold of the final
    // label scorer, i.e. the same threshold the final pruning stage applies. It is derived here rather than
    // in the constructor because that index is only known once `labelScorers_` is available; taking the last
    // configured threshold instead would scale it off an entry that is otherwise ignored.
    if (wordEndScoreThresholdFactor_ != Core::Type<Score>::max) {
        Score const withinWordScoreThreshold = scoreThresholds_[finalScorerIdx];
        if (withinWordScoreThreshold == Core::Type<Score>::max) {
            error() << "Word-end score-threshold is relative to the score-threshold, but no score-threshold is set for the final label scorer";
            wordEndScoreThreshold_ = Core::Type<Score>::max;
        }
        else {
            wordEndScoreThreshold_ = wordEndScoreThresholdFactor_ * withinWordScoreThreshold;
            log() << "Use absolute word-end score-threshold of " << wordEndScoreThreshold_ << "; computed relative to within-word threshold " << withinWordScoreThreshold << " with factor " << wordEndScoreThresholdFactor_;
        }
    }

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
        log() << "Use sentence-end index " << sentenceEndLabelIndex_ << " inferred from lexicon";
    }
    else {
        error() << "No sentence end lemma or pronunciation defined";
    }

    if (silenceLemma_ and (silenceLemma_->syntacticTokenSequence()).size() != 0) {
        warning("Special lemma silence will be scored by the language model. To prevent the LM from scoring it, set an empty syntactic token sequence for it in the lexicon.");
    }

    // Create look-ups for state successors and exits of each state
    createSuccessorLookups();

    return true;
}

Core::Status TreeLabelsyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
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
    finalizeTime_.reset();
    for (auto& stat : numWithinWordHypsAfterIntermediatePruning_) {
        stat.clear();
    }
    numInputHyps_.clear();
    numWithinWordExtensionsAfterPrePruning_.clear();
    numTerminatedHypsAfterScorePruning_.clear();
    numTerminatedHypsAfterRecombination_.clear();
    numTerminatedHypsAfterBeamPruning_.clear();
    numActiveHypsAfterScorePruning_.clear();
    numActiveHypsAfterRecombination_.clear();
    numActiveHypsAfterBeamPruning_.clear();
    numWordEndExtensionsBeforePruning_.clear();
    numActiveWordEndHypsAfterPruning_.clear();
    numActiveWordEndHypsAfterScorePruning_.clear();
    numActiveWordEndHypsAfterRecombination_.clear();
    numActiveWordEndHypsAfterBeamPruning_.clear();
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

    if (segment != nullptr) {
        languageModel_->setSegment(segment);
        for (auto& hyp : beam_) {
            hyp.lmHistory = languageModel_->startHistory();
        }
    }

    finishedSegment_    = false;
    totalTimesteps_     = 0ul;
    currentSearchStep_  = 0ul;
    stepStatisticsOpen_ = false;

    initializationTime_.stop();

    openSearchSteps();
    return Core::Status();
}

Core::Status TreeLabelsyncBeamSearch::finishSegment() {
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

Core::Status TreeLabelsyncBeamSearch::putFeature(Nn::DataView const& feature) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInput(feature);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    ++totalTimesteps_;
    return Core::Status();
}

Core::Status TreeLabelsyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    Core::StopWatch::Scope timer(featureProcessingTime_);
    for (auto& labelScorer : labelScorers_) {
        auto status = labelScorer->addInputs(features, nTimesteps);
        if (not status.ok()) {
            return closeSearchStepsOnError(status);
        }
    }
    totalTimesteps_ += nTimesteps;
    return Core::Status();
}

Core::Ref<const Traceback> TreeLabelsyncBeamSearch::getCurrentBestTraceback() const {
    return getOutputHypothesis(beam_).trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> TreeLabelsyncBeamSearch::getCurrentBestWordLattice() const {
    auto& bestHypothesis = getOutputHypothesis(beam_);

    LatticeTrace endTrace(bestHypothesis.trace, 0, bestHypothesis.trace->time + 1, bestHypothesis.trace->score, {});

    for (auto const& hyp : beam_) {
        if (&hyp == &bestHypothesis or hyp.isActive != bestHypothesis.isActive) {
            continue;
        }
        auto siblingTrace = Core::ref(new LatticeTrace(hyp.trace, 0, hyp.trace->time, hyp.trace->score, {}));
        endTrace.appendSiblingToChain(siblingTrace);
    }

    return endTrace.buildWordLattice(lexicon_);
}

Core::Ref<const LatticeTrace> TreeLabelsyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getOutputHypothesis(beam_).trace;
}

Core::Ref<const LatticeTrace> TreeLabelsyncBeamSearch::getCommonPrefix() const {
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

Core::Expected<bool> TreeLabelsyncBeamSearch::decodeStep() {
    if (finishedSegment_) {
        return false;
    }
    size_t const numInputs       = std::max(totalTimesteps_, 1ul);
    size_t const ratioLimit      = static_cast<size_t>(std::ceil(std::max(maxLabelsPerTimestep_ * numInputs, 0.0f)));
    size_t const maxOutputLength = std::min(std::max(ratioLimit, maxLabelsLowerBound_), maxLabelsUpperBound_);
    if (currentSearchStep_ >= maxOutputLength) {
        warning() << "Terminated search after " << currentSearchStep_ << " steps: reached the output length limit of "
                  << maxOutputLength << " labels (" << maxLabelsPerTimestep_ << " labels per timestep * " << numInputs
                  << " inputs = " << ratioLimit << " rounded up, lower bound " << maxLabelsLowerBound_ << ", upper bound "
                  << (maxLabelsUpperBound_ == std::numeric_limits<int>::max() ? std::string("none") : std::to_string(maxLabelsUpperBound_)) << ")";
        finishedSegment_ = true;
        return false;
    }
    if (std::all_of(beam_.begin(), beam_.end(), [](LabelHypothesis const& hyp) { return not hyp.isActive; })) {
        log() << "Terminated search because all hypotheses reached sentence-end";
        finishedSegment_ = true;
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

    wordEndExpansionTime_.start();
    status = expandAndPruneWordEndHypotheses();
    wordEndExpansionTime_.stop();
    if (not status.ok()) {
        closeStepStatistics();
        recognitionTime_.stop();
        return std::unexpected(closeSearchStepsOnError(status));
    }

    // Prune terminated and active hypotheses by score according to the selected pruning strategy
    size_t const finalScorerIdx = labelScorers_.size() - 1;
    if (useScorePruning_[finalScorerIdx]) {
        pruneNewBeamByScore();

        size_t numActive        = numActiveHyps();
        size_t numActiveWordEnd = numActiveWordEndHyps();
        numTerminatedHypsAfterScorePruning_ += newBeam_.size() - numActive;
        numActiveHypsAfterScorePruning_ += numActive;
        numActiveWordEndHypsAfterScorePruning_ += numActiveWordEnd;
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-score-pruning", newBeam_.size() - numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-score-pruning", numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-word-end-hyps-after-score-pruning", numActiveWordEnd);
        }
    }

    // Recombine hypotheses with the same activity status, state, scoring context, and LM history
    recombinationTime_.start();
    recombination(newBeam_);
    recombinationTime_.stop();

    {
        size_t numActive        = numActiveHyps();
        size_t numActiveWordEnd = numActiveWordEndHyps();
        numTerminatedHypsAfterRecombination_ += newBeam_.size() - numActive;
        numActiveHypsAfterRecombination_ += numActive;
        numActiveWordEndHypsAfterRecombination_ += numActiveWordEnd;
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-recombination", newBeam_.size() - numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-recombination", numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-word-end-hyps-after-recombination", numActiveWordEnd);
        }
    }

    // Prune new beam by max beam size according to the selected pruning strategy
    pruneNewBeamBySize();

    {
        size_t numActive        = numActiveHyps();
        size_t numActiveWordEnd = numActiveWordEndHyps();
        numTerminatedHypsAfterBeamPruning_ += newBeam_.size() - numActive;
        numActiveHypsAfterBeamPruning_ += numActive;
        numActiveWordEndHypsAfterBeamPruning_ += numActiveWordEnd;
        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-beam-pruning", newBeam_.size() - numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-beam-pruning", numActive);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-word-end-hyps-after-beam-pruning", numActiveWordEnd);
        }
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

    recognitionTime_.stop();

    logStepStatistics();
    return true;
}

template<typename Element>
bool TreeLabelsyncBeamSearch::matchesHypothesisFilter(Element const& element, HypothesisFilter filter) const {
    switch (filter) {
        case HypothesisFilter::Any:
            return true;
        case HypothesisFilter::Active:
            return element.isActive;
        case HypothesisFilter::Terminated:
            return not element.isActive;
    }
    return false;
}

template<typename Element>
Element const* TreeLabelsyncBeamSearch::getBestHypothesis(
        std::vector<Element> const& elements,
        HypothesisFilter            filter) const {
    Element const* best = nullptr;

    for (auto const& element : elements) {
        if (not matchesHypothesisFilter(element, filter)) {
            continue;
        }

        if (best == nullptr or element < *best) {
            best = &element;
        }
    }

    return best;
}

TreeLabelsyncBeamSearch::LabelHypothesis const* TreeLabelsyncBeamSearch::getWorstHypothesis(
        std::vector<LabelHypothesis> const& hypotheses,
        HypothesisFilter                    filter) const {
    LabelHypothesis const* worst = nullptr;

    for (auto const& hyp : hypotheses) {
        if (not matchesHypothesisFilter(hyp, filter)) {
            continue;
        }

        if (worst == nullptr or hyp > *worst) {
            worst = &hyp;
        }
    }

    return worst;
}

TreeLabelsyncBeamSearch::LabelHypothesis const& TreeLabelsyncBeamSearch::getOutputHypothesis(std::vector<LabelHypothesis> const& hypotheses) const {
    auto const* result = getBestHypothesis(hypotheses, HypothesisFilter::Terminated);
    if (result != nullptr) {
        return *result;
    }
    result = getBestHypothesis(hypotheses, HypothesisFilter::Active);
    verify(result != nullptr);
    return *result;
}

void TreeLabelsyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }
}

void TreeLabelsyncBeamSearch::logOwnStatistics() const {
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
    statisticsChannel_ << Core::XmlFull("build-within-word-hyps-time", buildWithinWordHypsTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-expansion-time") + Core::XmlAttribute("total", wordEndExpansionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-extension-time") + Core::XmlAttribute("total", wordEndExtensionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-time", wordEndExtensionLmTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("word-end-extension-time");
    statisticsChannel_ << Core::XmlFull("word-end-score-pruning-time", wordEndScorePruningTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlOpen("word-end-hyp-building-time") + Core::XmlAttribute("total", wordEndHypBuildingTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlFull("lm-history-extension-time", lmHistoryExtensionTime_.elapsedMilliseconds());
    statisticsChannel_ << Core::XmlClose("word-end-hyp-building-time");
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
    numTerminatedHypsAfterScorePruning_.write(statisticsChannel_);
    numTerminatedHypsAfterRecombination_.write(statisticsChannel_);
    numTerminatedHypsAfterBeamPruning_.write(statisticsChannel_);
    numActiveHypsAfterScorePruning_.write(statisticsChannel_);
    numActiveHypsAfterRecombination_.write(statisticsChannel_);
    numActiveHypsAfterBeamPruning_.write(statisticsChannel_);
    numWordEndExtensionsBeforePruning_.write(statisticsChannel_);
    numActiveWordEndHypsAfterPruning_.write(statisticsChannel_);
    numActiveWordEndHypsAfterScorePruning_.write(statisticsChannel_);
    numActiveWordEndHypsAfterRecombination_.write(statisticsChannel_);
    numActiveWordEndHypsAfterBeamPruning_.write(statisticsChannel_);
    numActiveTrees_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Core::Expected<bool> TreeLabelsyncBeamSearch::scoreAndPruneExtensions() {
    /*
     * Collect all possible extensions for all hypotheses in the beam.
     * We build a list of all scoring contexts that need to be passed to the LabelScorer for scoring scored inside `scoringContexts_`.
     * `hypIndexToContextIndexMap_` stores the mapping, i.e. beam_[i].scoringContext = scoringContexts_[hypIndexToScoringContextMap_[i]].
     * Only active hypotheses contribute a context. For each subsequent scorer the list is rebuilt by
     * `prepareNextScoringContexts`.
     */
    withinWordExtensions_.clear();
    scoringContexts_.clear();
    scoringContexts_.reserve(beam_.size());
    hypIndexToContextIndexMap_.assign(beam_.size(), -1);

    // Only the scoring contexts of active hypotheses need to be forwarded; collect them here
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto const& hyp = beam_[hypIndex];
        if (not hyp.isActive) {
            continue;
        }

        hypIndexToContextIndexMap_[hypIndex] = scoringContexts_.size();
        scoringContexts_.push_back(hyp.scoringContexts.front());
    }

    // The number of hypotheses handed to the first label scorer. Terminated hypotheses stay in
    // the beam but contribute no context, so this is not the beam size.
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
         * Prune set of possible extensions by max beam size and possibly also by score, then
         * prepare the scoring contexts for the next scorer.
         */
        Core::StopWatch::Scope pruningTimer(intermediatePruningTimes_[scorerIdx]);
        scorePruning(withinWordExtensions_,
                     PruningParams{
                             .relativeThreshold = scoreThresholds_[scorerIdx],
                             .maxBeamSize       = isLastScorer ? withinWordExtensions_.size() : maxBeamSizes_[scorerIdx]});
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

void TreeLabelsyncBeamSearch::readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const {
    scoreSpans.assign(scoreAccessors.size(), std::nullopt);
    scoreTimes.assign(scoreAccessors.size(), 0);

    for (size_t accessorIdx = 0ul; accessorIdx < scoreAccessors.size(); ++accessorIdx) {
        if (scoreAccessors[accessorIdx]) {
            scoreSpans[accessorIdx] = (*scoreAccessors[accessorIdx])->getScores();
            scoreTimes[accessorIdx] = (*scoreAccessors[accessorIdx])->getTime();
        }
    }
}

void TreeLabelsyncBeamSearch::createWithinWordExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    auto const& labelScorer      = labelScorers_.front();
    Score       currentBestScore = Core::Type<Score>::max;

    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        auto const& hyp = beam_[hypIndex];
        if (not hyp.isActive) {
            continue;
        }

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

            auto transitionType = Nn::TransitionType::LABEL_TO_LABEL;
            if (hyp.currentToken == Nn::invalidLabelIndex) {
                transitionType = Nn::TransitionType::INITIAL_LABEL;
            }
            if (tokenIdx == sentenceEndLabelIndex_) {
                transitionType = Nn::TransitionType::SENTENCE_END;
            }

            auto extScore = hyp.score;
            auto extTime  = hyp.trace->time;
            if (labelScorer->scoresTransition(transitionType)) {
                extScore += Nn::lookupScore(scoreSpan, *scoreAccessor, transitionType, tokenIdx);
                extTime = std::max(extTime, scoreTime);
            }

            // Pre-prune based on score before creating extension instance and appending to list
            if (useScorePruning_.front() and extScore > currentBestScore + scoreThresholds_.front()) {
                continue;
            }
            currentBestScore = std::min(currentBestScore, extScore);

            withinWordExtensions_.push_back(
                    {.nextToken      = tokenIdx,
                     .nextState      = successorState,
                     .timeframe      = extTime,
                     .score          = extScore,
                     .transitionType = transitionType,
                     .baseHypIndex   = hypIndex});
        }
    }
}

void TreeLabelsyncBeamSearch::updateWithinWordExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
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

void TreeLabelsyncBeamSearch::prepareNextScoringContexts(size_t scorerIdx) {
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

Core::Status TreeLabelsyncBeamSearch::buildNewBeamFromExtensions() {
    newBeam_.clear();

    for (auto const& hyp : beam_) {
        if (not hyp.isActive) {
            newBeam_.push_back(hyp);
        }
    }

    for (auto const& extension : withinWordExtensions_) {
        auto const& baseHyp = beam_[extension.baseHypIndex];

        std::vector<Nn::ScoringContextRef> newScoringContexts;
        newScoringContexts.reserve(labelScorers_.size());
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            newScoringContexts.push_back(TRY(labelScorers_[scorerIdx]->extendedScoringContext(baseHyp.scoringContexts[scorerIdx], extension.nextToken, extension.transitionType)));
        }
        newBeam_.push_back({baseHyp, extension, newScoringContexts, lengthNormScale_});
    }
    return Core::Status();
}

Core::Status TreeLabelsyncBeamSearch::expandAndPruneWordEndHypotheses() {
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

    wordEndScorePruningTime_.start();
    pruneWordEndExtensions();
    wordEndScorePruningTime_.stop();
    numActiveWordEndHypsAfterPruning_ += wordEndExtensions_.size();
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlFull("num-word-end-hyps-after-pruning", wordEndExtensions_.size());
    }

    wordEndHypBuildingTime_.start();
    buildWordEndHypotheses();
    wordEndHypBuildingTime_.stop();
    return Core::Status();
}

Core::Status TreeLabelsyncBeamSearch::createWordEndExtensions() {
    wordEndExtensions_.clear();

    for (size_t hypIndex = 0ul; hypIndex < newBeam_.size(); ++hypIndex) {
        auto const& hyp = newBeam_[hypIndex];

        // Terminated hypotheses that are already in a root state have been expanded to word-end
        // hypotheses at termination time and can't yield new ones
        if (not hyp.isActive and network_->isRoot(hyp.currentState)) {
            continue;
        }

        // All exits below share this hypothesis' scoring contexts, so each accessor is fetched
        // only once. A scorer that is not ready to score leaves its slot empty and is retried.
        wordEndScoreAccessors_.assign(labelScorers_.size(), Nn::ScoreAccessorRef());

        // Create one word-end hypothesis for each exit
        for (size_t i = stateExitsOffset_[hyp.currentState]; i < stateExitsOffset_[hyp.currentState + 1]; ++i) {
            const PersistentStateTree::Exit exit      = stateExits_[i];
            auto const*                     lemmaPron = lexicon_->lemmaPronunciation(exit.pronunciation);
            auto const*                     lemma     = lemmaPron->lemma();

            if (not hyp.isActive) {
                // Expand freshly terminated hypothesis to a word-end hypothesis with the sentence-end LM score
                wordEndExtensionLmTime_.start();
                Score sentenceEndScore = languageModel_->sentenceEndScore(hyp.lmHistory);
                wordEndExtensionLmTime_.stop();

                wordEndExtensions_.push_back({
                        .pron           = lemmaPron,
                        .rootState      = exit.transitState,
                        .score          = hyp.score + sentenceEndScore,
                        .timeframe      = hyp.timeframe,
                        .transitionType = Nn::TransitionType::SENTENCE_END,
                        .baseHypIndex   = hypIndex,
                        .isActive       = false,
                });
                continue;
            }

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
                    .timeframe       = hyp.timeframe,
                    .transitionType  = wordEndTransitionType,
                    .baseHypIndex    = hypIndex,
                    .isActive        = true,
                    .lmPrefixHistory = lmPrefixHistory,
            });
        }
    }
    return Core::Status();
}

void TreeLabelsyncBeamSearch::pruneWordEndExtensions() {
    /*
     * Prune set of word-end hypotheses by max beam size and possibly also by score
     * according to the selected pruning strategy. Terminated candidates have received their
     * sentence-end LM score at this point and are thus complete, while active ones still have
     * the rest of the sentence to pay for, so the two are not comparable in `separate` mode.
     */
    PruningParams params{
            .relativeThreshold = wordEndScoreThreshold_,
            .maxBeamSize       = maxWordEndBeamSize_};

    if (pruningStrategyType_ == PruningStrategyJoint) {
        scorePruning(wordEndExtensions_, params);
        return;
    }

    // There are no word-end extensions at all in most steps, so the best one is optional here
    auto        activeParams  = params;
    auto const* bestExtension = getBestHypothesis(wordEndExtensions_, HypothesisFilter::Any);
    if (bestExtension != nullptr) {
        activeParams.referenceScore = bestExtension->pruningScore();
    }

    separateScorePruning(wordEndExtensions_, activeParams, params);
}

void TreeLabelsyncBeamSearch::buildWordEndHypotheses() {
    // Create new word-end label hypotheses from word-end extension candidates and update the LM history
    wordEndHypotheses_.clear();

    for (auto const& extension : wordEndExtensions_) {
        auto const& baseHyp = newBeam_[extension.baseHypIndex];

        // The LM history is not extended for terminated hypotheses since sentence-end is the last LM scoring step
        auto newLmHistory = baseHyp.lmHistory;
        if (baseHyp.isActive) {
            // The preceding syntactic tokens have already been appended during scoring
            newLmHistory    = extension.lmPrefixHistory;
            auto const& sts = extension.pron->lemma()->syntacticTokenSequence();
            if (sts.size() != 0) {
                lmHistoryExtensionTime_.start();
                newLmHistory = languageModel_->extendedHistory(newLmHistory, sts[sts.size() - 1]);
                lmHistoryExtensionTime_.stop();
            }
        }

        wordEndHypotheses_.push_back({baseHyp, extension, newLmHistory, lengthNormScale_});
    }

    // Freshly terminated hypotheses have been expanded to word-end hypotheses, so the base hypotheses are removed
    newBeam_.erase(
            std::remove_if(
                    newBeam_.begin(),
                    newBeam_.end(),
                    [this](LabelHypothesis const& hyp) { return not hyp.isActive and not network_->isRoot(hyp.currentState); }),
            newBeam_.end());

    newBeam_.insert(newBeam_.end(), wordEndHypotheses_.begin(), wordEndHypotheses_.end());
}

void TreeLabelsyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void TreeLabelsyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void TreeLabelsyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void TreeLabelsyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status TreeLabelsyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

void TreeLabelsyncBeamSearch::logStepStatistics() {
    if (debugChannel_.isOpen()) {
        std::stringstream ssActive;
        std::stringstream ssTerminated;
        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            auto const& hyp = beam_[hypIdx];
            if (not hyp.isActive) {
                ssTerminated << "Terminated hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
            }
            else {
                ssActive << "Active hypothesis " << hypIdx + 1ul << ":  " << beam_[hypIdx].toString() << "\n";
            }
        }
        ssActive << "\n";
        ssTerminated << "\n";
        debugChannel_ << ssActive.str() << ssTerminated.str();
    }

    std::vector<Lm::History> seenHistories;
    for (auto const& hyp : beam_) {
        if (std::find(seenHistories.begin(), seenHistories.end(), hyp.lmHistory) == seenHistories.end()) {
            seenHistories.push_back(hyp.lmHistory);
        }
    }
    numActiveTrees_ += seenHistories.size();

    if (stepwiseStatisticsChannel_.isOpen()) {
        size_t numActive = std::accumulate(
                beam_.begin(), beam_.end(), 0ul,
                [](size_t acc, auto const& hyp) { return acc + static_cast<size_t>(hyp.isActive); });
        stepwiseStatisticsChannel_ << Core::XmlFull("terminated-hyps", beam_.size() - numActive);
        stepwiseStatisticsChannel_ << Core::XmlFull("active-hyps", numActive);
        stepwiseStatisticsChannel_ << Core::XmlFull("num-active-trees", seenHistories.size());
        auto const* bestTerminatedHyp  = getBestHypothesis(beam_, HypothesisFilter::Terminated);
        auto const* worstTerminatedHyp = getWorstHypothesis(beam_, HypothesisFilter::Terminated);
        auto const* bestActiveHyp      = getBestHypothesis(beam_, HypothesisFilter::Active);
        auto const* worstActiveHyp     = getWorstHypothesis(beam_, HypothesisFilter::Active);
        if (bestTerminatedHyp != nullptr) {
            stepwiseStatisticsChannel_ << Core::XmlFull("best-terminated-hyp-score", bestTerminatedHyp->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("best-terminated-hyp-normalized-score", bestTerminatedHyp->scaledScore);
        }
        if (worstTerminatedHyp != nullptr) {
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-terminated-hyp-score", worstTerminatedHyp->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-terminated-hyp-normalized-score", worstTerminatedHyp->scaledScore);
        }
        if (bestActiveHyp != nullptr) {
            stepwiseStatisticsChannel_ << Core::XmlFull("best-active-hyp-score", bestActiveHyp->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("best-active-hyp-normalized-score", bestActiveHyp->scaledScore);
        }
        if (worstActiveHyp != nullptr) {
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-active-hyp-score", worstActiveHyp->score);
            stepwiseStatisticsChannel_ << Core::XmlFull("worst-active-hyp-normalized-score", worstActiveHyp->scaledScore);
        }
    }

    closeStepStatistics();
}

void TreeLabelsyncBeamSearch::pruneNewBeamByScore() {
    size_t const finalScorerIdx = labelScorers_.size() - 1;
    beamPruningTime_.start();
    auto        relativeThreshold = scoreThresholds_[finalScorerIdx];
    auto const* bestHypothesis    = getBestHypothesis(newBeam_, HypothesisFilter::Any);
    verify(bestHypothesis != nullptr);

    switch (pruningStrategyType_) {
        case PruningStrategyJoint:
            if (lengthNormScale_ != 0) {
                relativeThreshold /= std::pow(bestHypothesis->length, lengthNormScale_);
            }
            scorePruning(newBeam_,
                         PruningParams{
                                 .relativeThreshold = relativeThreshold,
                                 .maxBeamSize       = newBeam_.size()});
            break;
        case PruningStrategySeparate: {
            auto                 activeRelativeThreshold     = relativeThreshold;
            auto                 terminatedRelativeThreshold = relativeThreshold;
            std::optional<Score> terminatedReferenceScore;
            auto const*          bestTerminatedHypothesis = getBestHypothesis(newBeam_, HypothesisFilter::Terminated);
            if (bestTerminatedHypothesis != nullptr) {
                terminatedReferenceScore = bestTerminatedHypothesis->pruningScore();
            }
            if (lengthNormScale_ != 0) {
                activeRelativeThreshold /= std::pow(bestHypothesis->length, lengthNormScale_);
                if (bestTerminatedHypothesis != nullptr) {
                    terminatedRelativeThreshold /= std::pow(bestTerminatedHypothesis->length, lengthNormScale_);
                }
            }
            separateScorePruning(
                    newBeam_,
                    PruningParams{
                            .relativeThreshold = activeRelativeThreshold,
                            .maxBeamSize       = newBeam_.size(),
                            .referenceScore    = bestHypothesis->pruningScore()},
                    PruningParams{
                            .relativeThreshold = terminatedRelativeThreshold,
                            .maxBeamSize       = newBeam_.size(),
                            .referenceScore    = terminatedReferenceScore});
            break;
        }
    }
    beamPruningTime_.stop();
}

void TreeLabelsyncBeamSearch::pruneNewBeamBySize() {
    size_t const finalScorerIdx = labelScorers_.size() - 1;
    beamPruningTime_.start();
    switch (pruningStrategyType_) {
        case PruningStrategyJoint:
            scorePruning(newBeam_,
                         PruningParams{
                                 .relativeThreshold = Core::Type<Score>::max,
                                 .maxBeamSize       = maxBeamSizes_[finalScorerIdx]});
            break;
        case PruningStrategySeparate: {
            auto finalBeamSize = maxBeamSizes_[finalScorerIdx];
            separateScorePruning(
                    newBeam_,
                    PruningParams{
                            .relativeThreshold = Core::Type<Score>::max,
                            .maxBeamSize       = finalBeamSize},
                    PruningParams{
                            .relativeThreshold = Core::Type<Score>::max,
                            .maxBeamSize       = finalBeamSize});
            break;
        }
    }
    beamPruningTime_.stop();
}

template<typename Element>
void TreeLabelsyncBeamSearch::scorePruning(std::vector<Element>& hypotheses, PruningParams const& pruningParams) {
    if (hypotheses.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and hypotheses.size() > pruningParams.maxBeamSize) {
        // Plain max beam size pruning: drop non-finite scores (as histogram pruning does), then keep exactly the maxBeamSize best
        hypotheses.erase(std::remove_if(hypotheses.begin(), hypotheses.end(), [](auto const& hyp) { return isInfinite(hyp.score); }), hypotheses.end());
        if (hypotheses.size() > pruningParams.maxBeamSize) {
            std::nth_element(hypotheses.begin(), hypotheses.begin() + pruningParams.maxBeamSize, hypotheses.end(), [](auto const& a, auto const& b) { return a.pruningScore() < b.pruningScore(); });
            hypotheses.resize(pruningParams.maxBeamSize);
        }
    }

    // Find ranges for score histogram and setting absolute threshold
    Score  lowerScore         = Core::Type<Score>::max;
    Score  upperScore         = Core::Type<Score>::min;
    size_t numFiniteScoreHyps = 0ul;

    for (auto const& hyp : hypotheses) {
        if (isInfinite(hyp.score)) {
            continue;
        }
        ++numFiniteScoreHyps;
        lowerScore = std::min(lowerScore, hyp.pruningScore());
        upperScore = std::max(upperScore, hyp.pruningScore());
    }

    if (lowerScore > upperScore) {
        // No hypothesis with finite score is present in the beam
        hypotheses.clear();
        return;
    }

    if (hypotheses.size() <= pruningParams.maxBeamSize and pruningParams.relativeThreshold == Core::Type<Score>::max) {
        // Neither relative score pruning nor max beam size pruning triggers
        return;
    }

    if (pruningParams.relativeThreshold != Core::Type<Score>::max and pruningParams.referenceScore and lowerScore > *pruningParams.referenceScore + pruningParams.relativeThreshold) {
        // Even the lowest score is not in range of `referenceScore`, so everything will be pruned
        hypotheses.clear();
        return;
    }

    if (lowerScore == upperScore) {
        // All finite scores are the same (usually only happens when exactly 1 hyp is active)
        if (hypotheses.size() > pruningParams.maxBeamSize) {
            if (numFiniteScoreHyps < hypotheses.size()) {
                // Move the hyps with finite score to the front so that only hyps with non-finite score are cut off
                std::stable_partition(hypotheses.begin(), hypotheses.end(), [](auto const& hyp) {
                    return not isInfinite(hyp.score);
                });
            }
            hypotheses.resize(std::min(pruningParams.maxBeamSize, numFiniteScoreHyps));
        }
        return;
    }

    Score absoluteThreshold = upperScore;

    // Pruning by relative score threshold
    if (pruningParams.relativeThreshold != Core::Type<Score>::max) {
        absoluteThreshold = pruningParams.referenceScore.value_or(lowerScore) + pruningParams.relativeThreshold;
    }

    // Pruning by max beam size
    if (hypotheses.size() > pruningParams.maxBeamSize) {
        scoreHistogram_.clear();
        scoreHistogram_.setLimits(lowerScore, upperScore);

        for (auto const& hyp : hypotheses) {
            if (isInfinite(hyp.score)) {
                continue;
            }
            scoreHistogram_ += hyp.pruningScore();
        }

        absoluteThreshold = std::min(absoluteThreshold, scoreHistogram_.quantile(pruningParams.maxBeamSize));
    }

    if (absoluteThreshold >= upperScore) {
        // Nothing will be pruned
        return;
    }

    // Remove elements with pruningScore() > absoluteThreshold
    hypotheses.erase(
            std::remove_if(
                    hypotheses.begin(),
                    hypotheses.end(),
                    [absoluteThreshold](auto const& hyp) { return hyp.pruningScore() > absoluteThreshold; }),
            hypotheses.end());
}

template void TreeLabelsyncBeamSearch::scorePruning<TreeLabelsyncBeamSearch::WithinWordExtensionCandidate>(std::vector<TreeLabelsyncBeamSearch::WithinWordExtensionCandidate>&, PruningParams const&);
template void TreeLabelsyncBeamSearch::scorePruning<TreeLabelsyncBeamSearch::WordEndExtensionCandidate>(std::vector<TreeLabelsyncBeamSearch::WordEndExtensionCandidate>&, PruningParams const&);
template void TreeLabelsyncBeamSearch::scorePruning<TreeLabelsyncBeamSearch::LabelHypothesis>(std::vector<TreeLabelsyncBeamSearch::LabelHypothesis>&, PruningParams const&);

template<typename Element>
void TreeLabelsyncBeamSearch::separateScorePruning(
        std::vector<Element>& hypotheses,
        PruningParams const&  activePruningParams,
        PruningParams const&  terminatedPruningParams) {
    if (hypotheses.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and hypotheses.size() > std::min(activePruningParams.maxBeamSize, terminatedPruningParams.maxBeamSize)) {
        // Plain max beam size pruning per pool: drop non-finite scores (as histogram pruning does), then keep exactly the maxBeamSize best
        auto byScore = [](auto const& a, auto const& b) { return a.pruningScore() < b.pruningScore(); };
        auto cut     = [&byScore](auto begin, auto end, size_t maxBeamSize) {
            if (static_cast<size_t>(end - begin) <= maxBeamSize) {
                return end;
            }
            end = std::remove_if(begin, end, [](auto const& element) { return isInfinite(element.score); });
            if (static_cast<size_t>(end - begin) > maxBeamSize) {
                std::nth_element(begin, begin + maxBeamSize, end, byScore);
                end = begin + maxBeamSize;
            }
            return end;
        };
        auto activeEnd = std::partition(hypotheses.begin(), hypotheses.end(), [](auto const& element) { return element.isActive; });
        // Terminated pool first, so that activeEnd stays valid
        hypotheses.erase(cut(activeEnd, hypotheses.end(), terminatedPruningParams.maxBeamSize), hypotheses.end());
        hypotheses.erase(cut(hypotheses.begin(), activeEnd, activePruningParams.maxBeamSize), activeEnd);
    }

    static constexpr size_t activeIdx     = 0ul;
    static constexpr size_t terminatedIdx = 1ul;
    static constexpr size_t numPools      = 2ul;

    PruningParams const* pruningParams[numPools] = {&activePruningParams, &terminatedPruningParams};
    Histogram*           histograms[numPools]    = {&activeScoreHistogram_, &terminatedScoreHistogram_};

    size_t numElements[numPools]            = {0ul, 0ul};
    size_t numFiniteScoreElements[numPools] = {0ul, 0ul};
    Score  lowerScores[numPools]            = {Core::Type<Score>::max, Core::Type<Score>::max};
    Score  upperScores[numPools]            = {Core::Type<Score>::min, Core::Type<Score>::min};
    Score  absoluteThresholds[numPools]     = {Core::Type<Score>::max, Core::Type<Score>::max};
    bool   pruneAll[numPools]               = {false, false};
    bool   noPruning[numPools]              = {false, false};
    bool   allScoresEqual[numPools]         = {false, false};

    for (auto const& hyp : hypotheses) {
        size_t const poolIdx = hyp.isActive ? activeIdx : terminatedIdx;
        ++numElements[poolIdx];

        if (isInfinite(hyp.score)) {
            continue;
        }

        ++numFiniteScoreElements[poolIdx];
        auto pruningScore    = hyp.pruningScore();
        lowerScores[poolIdx] = std::min(lowerScores[poolIdx], pruningScore);
        upperScores[poolIdx] = std::max(upperScores[poolIdx], pruningScore);
    }

    for (size_t poolIdx = 0ul; poolIdx < numPools; ++poolIdx) {
        auto const& params = pruningParams[poolIdx];
        bool const  active = poolIdx == activeIdx;

        if (numElements[poolIdx] == 0ul) {
            continue;
        }

        if (numFiniteScoreElements[poolIdx] == 0ul) {
            // No hypothesis with finite score is present in this pool
            pruneAll[poolIdx] = true;
            continue;
        }

        if (numElements[poolIdx] <= params->maxBeamSize and params->relativeThreshold == Core::Type<Score>::max) {
            // Neither relative score pruning nor max beam size pruning triggers
            noPruning[poolIdx] = true;
            continue;
        }

        absoluteThresholds[poolIdx] = upperScores[poolIdx];

        if (params->relativeThreshold != Core::Type<Score>::max) {
            absoluteThresholds[poolIdx] = params->referenceScore.value_or(lowerScores[poolIdx]) + params->relativeThreshold;
            if (lowerScores[poolIdx] > absoluteThresholds[poolIdx]) {
                // Even the lowest score is not in range of `referenceScore`, so everything in this pool will be pruned
                pruneAll[poolIdx] = true;
                continue;
            }
        }

        if (numElements[poolIdx] > params->maxBeamSize) {
            if (lowerScores[poolIdx] == upperScores[poolIdx]) {
                // A score threshold cannot separate equal scores, so keep the first maxBeamSize hypotheses in this pool.
                allScoresEqual[poolIdx] = numFiniteScoreElements[poolIdx] > params->maxBeamSize;
                continue;
            }

            if (numFiniteScoreElements[poolIdx] > params->maxBeamSize) {
                histograms[poolIdx]->clear();
                histograms[poolIdx]->setLimits(lowerScores[poolIdx], upperScores[poolIdx]);

                for (auto const& hyp : hypotheses) {
                    if (hyp.isActive == active and not isInfinite(hyp.score)) {
                        *histograms[poolIdx] += hyp.pruningScore();
                    }
                }

                absoluteThresholds[poolIdx] = std::min(
                        absoluteThresholds[poolIdx],
                        histograms[poolIdx]->quantile(params->maxBeamSize));
            }
        }
    }

    size_t numKept[numPools] = {0ul, 0ul};
    auto   writeIt           = hypotheses.begin();
    for (auto readIt = hypotheses.begin(); readIt != hypotheses.end(); ++readIt) {
        size_t const poolIdx = readIt->isActive ? activeIdx : terminatedIdx;

        bool eraseHyp;
        if (pruneAll[poolIdx]) {
            eraseHyp = true;
        }
        else if (noPruning[poolIdx]) {
            eraseHyp = false;
        }
        else if (readIt->pruningScore() > absoluteThresholds[poolIdx]) {
            eraseHyp = true;
        }
        else if (allScoresEqual[poolIdx]) {
            eraseHyp = numKept[poolIdx] >= pruningParams[poolIdx]->maxBeamSize;
        }
        else {
            eraseHyp = false;
        }

        if (not eraseHyp) {
            ++numKept[poolIdx];
            if (writeIt != readIt) {
                *writeIt = std::move(*readIt);
            }
            ++writeIt;
        }
    }

    hypotheses.erase(writeIt, hypotheses.end());
}

template void TreeLabelsyncBeamSearch::separateScorePruning<TreeLabelsyncBeamSearch::WordEndExtensionCandidate>(std::vector<TreeLabelsyncBeamSearch::WordEndExtensionCandidate>&, PruningParams const&, PruningParams const&);
template void TreeLabelsyncBeamSearch::separateScorePruning<TreeLabelsyncBeamSearch::LabelHypothesis>(std::vector<TreeLabelsyncBeamSearch::LabelHypothesis>&, PruningParams const&, PruningParams const&);

void TreeLabelsyncBeamSearch::recombination(std::vector<TreeLabelsyncBeamSearch::LabelHypothesis>& hypotheses) {
    if (not recombinationEnabled_) {
        return;
    }

    // Represents a unique combination of StateId, ScoringContext, LmHistory and activity status
    struct RecombinationContext {
        StateId                            state;
        std::vector<Nn::ScoringContextRef> scoringContexts;
        Lm::History                        lmHistory;
        bool                               isActive;

        RecombinationContext(LabelHypothesis const& hyp)
                : state(hyp.currentState), scoringContexts(hyp.scoringContexts), lmHistory(hyp.lmHistory), isActive(hyp.isActive) {}

        bool operator==(const RecombinationContext& other) const {
            if (state != other.state) {
                return false;
            }
            if (isActive != other.isActive) {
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
            hash        = Core::combineHashes(hash, static_cast<size_t>(context.isActive));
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

        bool const isWordEnd = network_->isRoot(hyp.currentState);

        if (inserted) {
            // First time seeing this combination so move it over to `newHypotheses`
            tempHypotheses_.push_back(std::move(hyp));
            it->second = &tempHypotheses_.back();
        }
        else {
            if (isWordEnd) {
                verify(not hyp.trace->sibling);
            }

            auto* existingHyp = it->second;
            if (hyp.score < existingHyp->score) {
                // New hyp is better
                if (isWordEnd) {
                    hyp.trace->sibling = existingHyp->trace;
                }
                // Replace in `newHypotheses`
                *existingHyp = std::move(hyp);  // Overwrite in-place
            }
            else if (isWordEnd) {
                // New hyp is worse -> add to existing one as sibling
                hyp.trace->sibling          = existingHyp->trace->sibling;
                existingHyp->trace->sibling = hyp.trace;
            }
        }
    }

    hypotheses.swap(tempHypotheses_);
}

size_t TreeLabelsyncBeamSearch::numActiveHyps() const {
    return std::accumulate(
            newBeam_.begin(),
            newBeam_.end(),
            0ul,
            [](size_t acc, auto const& hyp) { return acc + static_cast<size_t>(hyp.isActive); });
}

size_t TreeLabelsyncBeamSearch::numActiveWordEndHyps() const {
    return std::accumulate(
            newBeam_.begin(),
            newBeam_.end(),
            0ul,
            [this](size_t acc, auto const& hyp) { return acc + static_cast<size_t>(hyp.isActive and network_->isRoot(hyp.currentState)); });
}

void TreeLabelsyncBeamSearch::createSuccessorLookups() {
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
                stateExits_.push_back(network_->exits[it.label()]);
            }
        }
    }
    stateSuccessorsOffset_[numStates] = stateSuccessors_.size();
    stateExitsOffset_[numStates]      = stateExits_.size();
}

Core::Status TreeLabelsyncBeamSearch::finalizeHypotheses() {
    // Only keep terminated hypotheses (they already contain the sentence-end AM and LM score)
    newBeam_.clear();
    for (auto const& hyp : beam_) {
        if (not hyp.isActive) {
            newBeam_.push_back(hyp);
        }
    }

    if (not newBeam_.empty()) {
        beam_.swap(newBeam_);
        return Core::Status();
    }
    warning("No terminated hypothesis at segment end.");

    // Fall back to active hypotheses at a word end
    tempHypotheses_.clear();
    for (auto const& hyp : beam_) {
        if (network_->isRoot(hyp.currentState)) {
            tempHypotheses_.push_back(hyp);
        }
    }

    if (tempHypotheses_.empty()) {  // There was also no word-end hypothesis in the beam
        warning("No active word-end hypothesis at segment end.");

        if (sentenceEndFallback_) {
            log() << "Use sentence-end fallback";
            // The trace of the unfinished word keeps an empty pronunciation
            tempHypotheses_ = beam_;
        }
        else {  // No valid final hypotheses and no sentence-end fallback
            // Construct an empty hypothesis with a lattice containing only one empty pronunciation from start to end
            newBeam_.push_back(LabelHypothesis());
            newBeam_.front().trace->time          = beam_.front().trace->time;  // Retrieve the timeframe from any hyp in the old beam
            newBeam_.front().trace->pronunciation = nullptr;
            newBeam_.front().trace->predecessor   = Core::ref(new LatticeTrace(0, {0, 0}, {}));
            beam_.swap(newBeam_);
            return Core::Status();
        }
    }

    // Terminate the fallback hypotheses like a normal sentence-end prediction
    withinWordExtensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < tempHypotheses_.size(); ++hypIndex) {
        auto const& hyp = tempHypotheses_[hypIndex];
        withinWordExtensions_.push_back(
                {.nextToken      = sentenceEndLabelIndex_,
                 .nextState      = hyp.currentState,
                 .timeframe      = hyp.trace->time,
                 .score          = hyp.score,
                 .transitionType = Nn::TransitionType::SENTENCE_END,
                 .baseHypIndex   = hypIndex});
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
        newBeam_.push_back({baseHyp, ext, baseHyp.scoringContexts, lengthNormScale_});
    }

    wordEndExtensions_.clear();
    for (size_t hypIndex = 0ul; hypIndex < newBeam_.size(); ++hypIndex) {
        auto const& hyp = newBeam_[hypIndex];
        // Add the LM's sentence-end score
        // The LM history is not updated as this is the last LM scoring step
        finalizeLmTime_.start();
        Lm::Score sentenceEndScore = languageModel_->sentenceEndScore(hyp.lmHistory);
        finalizeLmTime_.stop();
        wordEndExtensions_.push_back({
                .pron           = sentenceEndLemma_->pronunciations().first,
                .rootState      = hyp.currentState,
                .score          = hyp.score + sentenceEndScore,
                .timeframe      = hyp.timeframe,
                .transitionType = Nn::TransitionType::SENTENCE_END,
                .baseHypIndex   = hypIndex,
        });
    }

    tempHypotheses_.clear();
    for (size_t extensionIdx = 0ul; extensionIdx < wordEndExtensions_.size(); ++extensionIdx) {
        auto&       ext     = wordEndExtensions_[extensionIdx];
        auto const& baseHyp = newBeam_[ext.baseHypIndex];
        tempHypotheses_.push_back({baseHyp, ext, baseHyp.lmHistory, lengthNormScale_});
    }

    beam_.swap(tempHypotheses_);
    return Core::Status();
}

}  // namespace Search
