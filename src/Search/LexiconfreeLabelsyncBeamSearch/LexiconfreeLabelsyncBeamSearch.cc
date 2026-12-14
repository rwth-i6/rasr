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

#include "LexiconfreeLabelsyncBeamSearch.hh"

#include <algorithm>
#include <numeric>
#include <strings.h>

#include <Core/CollapsedVector.hh>
#include <Core/XmlStream.hh>
#include <Math/Utilities.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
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

LexiconfreeLabelsyncBeamSearch::LabelHypothesis::LabelHypothesis()
        : scoringContexts(),
          currentToken(Nn::invalidLabelIndex),
          length(0),
          score(0.0),
          scaledScore(0.0),
          trace(Core::ref(new LatticeTrace(0, {0, 0}, {}))),
          isActive(true) {}

LexiconfreeLabelsyncBeamSearch::LabelHypothesis::LabelHypothesis(
        LexiconfreeLabelsyncBeamSearch::LabelHypothesis const&    base,
        LexiconfreeLabelsyncBeamSearch::ExtensionCandidate const& extension,
        std::vector<Nn::ScoringContextRef> const&                 newScoringContexts,
        float                                                     lengthNormScale)
        : scoringContexts(newScoringContexts),
          currentToken(extension.nextToken),
          score(extension.score),
          trace(),
          isActive(extension.isActive) {
    switch (extension.transitionType) {
        case Nn::TransitionType::LABEL_TO_LABEL:
        case Nn::TransitionType::BLANK_TO_LABEL:
        case Nn::TransitionType::INITIAL_LABEL:
        case Nn::TransitionType::SENTENCE_END:
        case Nn::TransitionType::LABEL_TO_NONWORD:
        case Nn::TransitionType::BLANK_TO_NONWORD:
        case Nn::TransitionType::NONWORD_TO_LABEL:
        case Nn::TransitionType::NONWORD_TO_NONWORD:
        case Nn::TransitionType::INITIAL_NONWORD:
            length = base.length + 1;
            break;
        default:
            length = base.length;
    }
    scaledScore = score / std::pow(length, lengthNormScale);

    Core::Ref<LatticeTrace> predecessor;
    switch (extension.transitionType) {
        case Nn::TransitionType::LABEL_LOOP:
        case Nn::TransitionType::BLANK_LOOP:
            predecessor = base.trace->predecessor;
            break;
        default:
            predecessor = base.trace;
            break;
    }
    trace = Core::ref(new LatticeTrace(
            predecessor,
            extension.pron,
            extension.timeframe + 1,
            {score, 0},
            {}));
}

std::string LexiconfreeLabelsyncBeamSearch::LabelHypothesis::toString() const {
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
 * === LexiconfreeLabelsyncBeamSearch ==
 * =====================================
 */

const Core::ParameterIntVector LexiconfreeLabelsyncBeamSearch::paramMaxBeamSizes(
        "max-beam-size",
        "Maximum number of hypotheses in the search beam."
        " The pruning-strategy-type determines whether active and terminated hypotheses share this limit or are limited separately."
        " Pruning is applied after each intermediate label scorer.",
        "",
        1);

const Core::ParameterFloatVector LexiconfreeLabelsyncBeamSearch::paramScoreThresholds(
        "score-threshold",
        "Prune hypotheses with a score that is at least this much worse than the pruning reference."
        " In joint pruning mode, the reference is the best hypothesis."
        " In separate pruning mode, active hypotheses use the overall best hypothesis and terminated hypotheses use the best terminated hypothesis."
        " If length normalization is enabled, the score threshold is added to the raw score before normalization."
        " Pruning is applied after each intermediate label scorer."
        " If not set, no score pruning will be done.",
        "",
        0,
        Core::Type<Score>::max);

const Core::ParameterInt LexiconfreeLabelsyncBeamSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses (very minor effect).",
        100,
        2);

const Core::ParameterBool LexiconfreeLabelsyncBeamSearch::paramEnableHistogramPruning(
        "enable-histogram-pruning",
        "Use histogram pruning for max-beam-size. If false, exactly the max-beam-size best hypotheses are kept.",
        true);

const Core::ParameterInt LexiconfreeLabelsyncBeamSearch::paramSentenceEndLabelIndex(
        "sentence-end-label-index",
        "Index of the sentence-end label in the lexicon."
        "Can also be inferred from lexicon if it has a lemma with `special='sentence-end'` or `special='sentence-boundary'`");

const Core::ParameterFloat LexiconfreeLabelsyncBeamSearch::paramLengthNormScale(
        "length-norm-scale",
        "Exponent of length for the hypothesis score length normalization. Scaled scores are computed as score / length^length_norm_scale.",
        0.0);

const Core::ParameterFloat LexiconfreeLabelsyncBeamSearch::paramMaxLabelsPerTimestep(
        "max-labels-per-timestep",
        "Maximum number of emitted labels per input timestep counted via `addInput`/`addInputs`.",
        1.0);

const Core::Choice LexiconfreeLabelsyncBeamSearch::choicePruningStrategyType(
        "joint", PruningStrategyJoint,
        "separate", PruningStrategySeparate,
        Core::Choice::endMark());

const Core::ParameterChoice LexiconfreeLabelsyncBeamSearch::paramPruningStrategyType(
        "pruning-strategy-type",
        &choicePruningStrategyType,
        "How active and terminated hypotheses are pruned."
        " Joint mode prunes both pools together."
        " Separate mode prunes terminated hypotheses against terminated hypotheses and active hypotheses against the overall best hypothesis.",
        PruningStrategyJoint);

const Core::Choice LexiconfreeLabelsyncBeamSearch::choiceRecombinationMode(
        "off", RecombinationModeOff,
        "on", RecombinationModeOn,
        Core::Choice::endMark());

const Core::ParameterChoice LexiconfreeLabelsyncBeamSearch::paramRecombinationMode(
        "recombination-mode",
        &choiceRecombinationMode,
        "Whether hypotheses with identical recombination state should be recombined.",
        RecombinationModeOn);

const Core::ParameterInt LexiconfreeLabelsyncBeamSearch::paramMaxExtensionsPerHyp(
        "max-extensions-per-hyp",
        "Maximum number of extensions per active hypothesis, taking the best labels according to the first label scorer."
        " If not set, this defaults to the first max-beam-size unless the first score-threshold is set, in which case it is not limited."
        " With enable-histogram-pruning=false the default does not change the best hypotheses; with histogram pruning"
        " the kept set can shift slightly. With a single label scorer, lattices can become sparser.",
        Core::Type<s32>::max,
        1);

const Core::ParameterInt LexiconfreeLabelsyncBeamSearch::paramCacheCleanupInterval(
        "cache-cleanup-interval",
        "Interval of search steps after which buffered inputs that are not needed anymore get cleaned up.",
        10,
        1);

LexiconfreeLabelsyncBeamSearch::LexiconfreeLabelsyncBeamSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          scoreHistogram_(paramNumHistogramBins(config)),
          activeScoreHistogram_(paramNumHistogramBins(config)),
          terminatedScoreHistogram_(paramNumHistogramBins(config)),
          histogramPruningEnabled_(paramEnableHistogramPruning(config)),
          lengthNormScale_(paramLengthNormScale(config)),
          maxLabelsPerTimestep_(paramMaxLabelsPerTimestep(config)),
          sentenceEndLabelIndex_(paramSentenceEndLabelIndex(config)),
          pruningStrategyType_(paramPruningStrategyType(config)),
          recombinationEnabled_(paramRecombinationMode(config) == RecombinationModeOn),
          maxExtensionsPerHyp_(Core::Type<size_t>::max),
          statisticsChannel_(config, "statistics"),
          stepwiseStatisticsChannel_(config, "stepwise-statistics"),
          cacheCleanupInterval_(paramCacheCleanupInterval(config)),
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
          numHypsAfterIntermediatePruning_(),
          numTerminatedHypsAfterScorePruning_("num-terminated-hyps-after-score-pruning"),
          numTerminatedHypsAfterRecombination_("num-terminated-hyps-after-recombination"),
          numTerminatedHypsAfterBeamPruning_("num-terminated-hyps-after-beam-pruning"),
          numActiveHypsAfterScorePruning_("num-active-hyps-after-score-pruning"),
          numActiveHypsAfterRecombination_("num-active-hyps-after-recombination"),
          numActiveHypsAfterBeamPruning_("num-active-hyps-after-beam-pruning"),
          currentSearchStep_(0ul),
          totalTimesteps_(0ul),
          finishedSegment_(false),
          searchStepsOpen_(false) {
    auto maxBeamSizes = paramMaxBeamSizes(config);
    maxBeamSizes_.insert(maxBeamSizes_.begin(), maxBeamSizes.begin(), maxBeamSizes.end());

    auto scoreThresholds = paramScoreThresholds(config);
    scoreThresholds_.insert(scoreThresholds_.begin(), scoreThresholds.begin(), scoreThresholds.end());
    for (size_t i = scoreThresholds_.size(); i < maxBeamSizes_.size(); ++i) {
        scoreThresholds_.push_back(Core::Type<Score>::max);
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

    if (sentenceEndLabelIndex_ != Core::Type<s32>::max) {
        log() << "Use sentence-end label with index " << sentenceEndLabelIndex_;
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

Speech::ModelCombination::Mode LexiconfreeLabelsyncBeamSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon;
}

bool LexiconfreeLabelsyncBeamSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_      = modelCombination.lexicon();
    labelScorers_ = modelCombination.labelScorers();
    verify(not labelScorers_.empty());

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
    numHypsAfterIntermediatePruning_.resize(labelScorers_.size(), Core::Statistics<u32>("num-hyps-after-intermediate-pruning"));
    scoreAndPruneExtensionsTimes_.resize(labelScorers_.size());
    scoringTimes_.resize(labelScorers_.size());
    scoreReadoutTimes_.resize(labelScorers_.size());
    intermediatePruningTimes_.resize(labelScorers_.size());

    switch (pruningStrategyType_) {
        case PruningStrategyJoint:
            break;
        case PruningStrategySeparate:
            if (not useScorePruning_[labelScorers_.size() - 1]) {
                error() << "pruning-strategy-type=separate requires a finite final score-threshold. Otherwise, the normal stop criterion can't trigger. Use pruning-strategy-type=joint for pure max-beam-size pruning.";
            }
            break;
    }

    auto sentenceEndLemma = lexicon_->specialLemma("sentence-end");
    if (!sentenceEndLemma) {
        sentenceEndLemma = lexicon_->specialLemma("sentence-boundary");
    }
    if (sentenceEndLemma) {
        if (sentenceEndLabelIndex_ == Core::Type<s32>::max) {
            sentenceEndLabelIndex_ = sentenceEndLemma->id();
            log() << "Use sentence-end index " << sentenceEndLabelIndex_ << " inferred from lexicon";
        }
        else if (sentenceEndLabelIndex_ != static_cast<Nn::LabelIndex>(sentenceEndLemma->id())) {
            warning() << "SentenceEnd lemma exists in lexicon with id " << sentenceEndLemma->id() << " but is overwritten by config parameter with value " << sentenceEndLabelIndex_;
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

    return true;
}

Core::Status LexiconfreeLabelsyncBeamSearch::enterSegment(Bliss::SpeechSegment const* segment) {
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
    for (auto& stat : numHypsAfterIntermediatePruning_) {
        stat.clear();
    }
    numInputHyps_.clear();
    numExtensionsAfterPrePruning_.clear();
    numTerminatedHypsAfterScorePruning_.clear();
    numTerminatedHypsAfterRecombination_.clear();
    numTerminatedHypsAfterBeamPruning_.clear();
    numActiveHypsAfterScorePruning_.clear();
    numActiveHypsAfterRecombination_.clear();
    numActiveHypsAfterBeamPruning_.clear();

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

    finishedSegment_    = false;
    totalTimesteps_     = 0ul;
    currentSearchStep_  = 0ul;
    stepStatisticsOpen_ = false;

    initializationTime_.stop();

    openSearchSteps();
    return Core::Status();
}

Core::Status LexiconfreeLabelsyncBeamSearch::finishSegment() {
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
    closeSearchSteps();
    logStatistics();
    finishedSegment_ = true;
    return Core::Status();
}

Core::Status LexiconfreeLabelsyncBeamSearch::putFeature(Nn::DataView const& feature) {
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

Core::Status LexiconfreeLabelsyncBeamSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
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

Core::Ref<const Traceback> LexiconfreeLabelsyncBeamSearch::getCurrentBestTraceback() const {
    return getOutputHypothesis(beam_).trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> LexiconfreeLabelsyncBeamSearch::getCurrentBestWordLattice() const {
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

Core::Ref<const LatticeTrace> LexiconfreeLabelsyncBeamSearch::getCurrentBestLatticeTrace() const {
    return getOutputHypothesis(beam_).trace;
}

Core::Ref<const LatticeTrace> LexiconfreeLabelsyncBeamSearch::getCommonPrefix() const {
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

void LexiconfreeLabelsyncBeamSearch::cutTracesBefore(Core::Ref<const LatticeTrace> const& trace) {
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

Core::Expected<bool> LexiconfreeLabelsyncBeamSearch::decodeStep() {
    if (finishedSegment_) {
        return false;
    }
    if (currentSearchStep_ >= maxLabelsPerTimestep_ * totalTimesteps_) {
        warning() << "Terminated search due to reaching max number of label outputs given input count";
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

    buildNewBeamTime_.start();
    auto status = buildNewBeamFromExtensions();
    buildNewBeamTime_.stop();
    if (not status.ok()) {
        closeStepStatistics();
        recognitionTime_.stop();
        return std::unexpected(closeSearchStepsOnError(status));
    }

    // Prune terminated and active hypotheses by score according to the selected pruning strategy
    size_t const finalScorerIdx = labelScorers_.size() - 1;
    if (useScorePruning_[finalScorerIdx]) {
        pruneNewBeamByScore();

        size_t numActive     = numActiveHyps();
        size_t numTerminated = newBeam_.size() - numActive;

        numTerminatedHypsAfterScorePruning_ += numTerminated;
        numActiveHypsAfterScorePruning_ += numActive;

        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-score-pruning", numTerminated);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-score-pruning", numActive);
        }
    }

    // Recombine hypotheses with the same scoring context, keeping only the best
    recombinationTime_.start();
    recombination();
    recombinationTime_.stop();

    {
        size_t numActive     = numActiveHyps();
        size_t numTerminated = newBeam_.size() - numActive;

        numTerminatedHypsAfterRecombination_ += numTerminated;
        numActiveHypsAfterRecombination_ += numActive;

        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-recombination", numTerminated);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-recombination", numActive);
        }
    }

    pruneNewBeamBySize();

    {
        size_t numActive     = numActiveHyps();
        size_t numTerminated = newBeam_.size() - numActive;

        numTerminatedHypsAfterBeamPruning_ += numTerminated;
        numActiveHypsAfterBeamPruning_ += numActive;

        if (stepwiseStatisticsChannel_.isOpen()) {
            stepwiseStatisticsChannel_ << Core::XmlFull("num-terminated-hyps-after-beam-pruning", numTerminated);
            stepwiseStatisticsChannel_ << Core::XmlFull("num-active-hyps-after-beam-pruning", numActive);
        }
    }

    ++currentSearchStep_;

    if (currentSearchStep_ % cacheCleanupInterval_ == 0) {
        for (size_t scorerIdx = 0ul; scorerIdx < labelScorers_.size(); ++scorerIdx) {
            Core::CollapsedVector<Nn::ScoringContextRef> activeContexts;
            for (auto const& hyp : newBeam_) {
                activeContexts.push_back(hyp.scoringContexts[scorerIdx]);
            }
            labelScorers_[scorerIdx]->cleanupCaches(activeContexts);
        }
    }

    beam_.swap(newBeam_);

    recognitionTime_.stop();

    logStepStatistics();
    return true;
}

template<typename Element>
bool LexiconfreeLabelsyncBeamSearch::matchesHypothesisFilter(Element const& element, HypothesisFilter filter) const {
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
Element const* LexiconfreeLabelsyncBeamSearch::getBestHypothesis(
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

LexiconfreeLabelsyncBeamSearch::LabelHypothesis const* LexiconfreeLabelsyncBeamSearch::getWorstHypothesis(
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

LexiconfreeLabelsyncBeamSearch::LabelHypothesis const& LexiconfreeLabelsyncBeamSearch::getOutputHypothesis(std::vector<LabelHypothesis> const& hypotheses) const {
    auto const* result = getBestHypothesis(hypotheses, HypothesisFilter::Terminated);
    if (result != nullptr) {
        return *result;
    }
    result = getBestHypothesis(hypotheses, HypothesisFilter::Active);
    verify(result != nullptr);
    return *result;
}

void LexiconfreeLabelsyncBeamSearch::logStatistics() const {
    logOwnStatistics();

    for (auto const& labelScorer : labelScorers_) {
        labelScorer->logStatistics();
    }
}

void LexiconfreeLabelsyncBeamSearch::logOwnStatistics() const {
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
    statisticsChannel_ << Core::XmlClose("timing-statistics");
    statisticsChannel_ << Core::XmlOpen("search-statistics");
    numInputHyps_.write(statisticsChannel_);
    numExtensionsAfterPrePruning_.write(statisticsChannel_);
    for (size_t i = 0ul; i < numHypsAfterIntermediatePruning_.size(); ++i) {
        numHypsAfterIntermediatePruning_[i].write(statisticsChannel_, {Core::XmlAttribute("scorer", i + 1)});
    }
    numTerminatedHypsAfterScorePruning_.write(statisticsChannel_);
    numTerminatedHypsAfterRecombination_.write(statisticsChannel_);
    numTerminatedHypsAfterBeamPruning_.write(statisticsChannel_);
    numActiveHypsAfterScorePruning_.write(statisticsChannel_);
    numActiveHypsAfterRecombination_.write(statisticsChannel_);
    numActiveHypsAfterBeamPruning_.write(statisticsChannel_);
    statisticsChannel_ << Core::XmlClose("search-statistics");
}

Core::Expected<bool> LexiconfreeLabelsyncBeamSearch::scoreAndPruneExtensions() {
    /*
     * We collect the scoring contexts that need to be passed to the LabelScorer into `scoringContexts_`.
     * `hypIndexToContextIndexMap_` maps a beam index to the position of its context in `scoringContexts_`,
     * i.e. beam_[i].scoringContexts.front() == scoringContexts_[hypIndexToContextIndexMap_[i]]. A value of -1
     * means that hypothesis contributes no context to `scoringContexts_`.
     * For the first label scorer only active hypotheses contribute a context. For each subsequent scorer the list
     * is rebuilt by `prepareNextScoringContexts`.
     */
    extensions_.clear();
    scoringContexts_.clear();
    scoringContexts_.reserve(beam_.size());
    hypIndexToContextIndexMap_.assign(beam_.size(), -1);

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
        pruneExtensions(scorerIdx, isLastScorer ? extensions_.size() : maxBeamSizes_[scorerIdx]);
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

void LexiconfreeLabelsyncBeamSearch::readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const {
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
void LexiconfreeLabelsyncBeamSearch::forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, Nn::LabelIndex currentToken, Visitor&& visit) {
    auto numTokens = allTokens_.size();

    if (not scoreSpan) {
        // No view: every token is a candidate, scored via `getScore`
        for (auto tokenIdx : allTokens_) {
            visit(tokenIdx, std::nullopt);
        }
        return;
    }

    // The score is only part of the extension score if the transition is scored. Otherwise, the tokens can't be
    // ranked, so we don't limit them. Apart from sentence-end and nonwords, all tokens have the same transition type.
    auto const& labelScorer      = labelScorers_.front();
    bool        currentIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), currentToken);
    auto        transitionType   = currentToken == Nn::invalidLabelIndex
                                           ? Nn::TransitionType::INITIAL_LABEL
                                           : (currentIsNonWord ? Nn::TransitionType::NONWORD_TO_LABEL : Nn::TransitionType::LABEL_TO_LABEL);
    if (maxExtensionsPerHyp_ == Core::Type<size_t>::max or not labelScorer->scoresTransition(transitionType)) {
        // All labels the view covers
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx < numTokens) {
                visit(tokenIdx, std::optional<Score>(score));
            }
        });
    }
    else {
        // The `maxExtensionsPerHyp_` best labels the view covers
        auto& heap = tokenSelectionHeap_;
        heap.clear();
        selectedTokens_.clear();
        scoreSpan->forEach([&](Nn::LabelIndex tokenIdx, Score score) {
            if (tokenIdx >= numTokens) {
                return;
            }
            // Sentence-end is always kept if it has its own pruning pool (separate pruning) or if its transition is not
            // scored, so it can't be ranked
            if (tokenIdx == sentenceEndLabelIndex_ and (pruningStrategyType_ == PruningStrategySeparate or not labelScorer->scoresTransition(Nn::TransitionType::SENTENCE_END))) {
                selectedTokens_.push_back(tokenIdx);
                return;
            }
            // Nonwords whose transition is not scored can't be ranked either
            if (std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), tokenIdx) and not labelScorer->scoresTransition(inferTransitionType(currentToken, tokenIdx))) {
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

    // The sentence end and nonwords are candidates even if the view doesn't cover them
    if (sentenceEndLabelIndex_ < numTokens and not scoreSpan->score(sentenceEndLabelIndex_)) {
        visit(sentenceEndLabelIndex_, std::nullopt);
    }
    for (auto tokenIdx : nonWordLabelIndices_) {
        if (tokenIdx < numTokens and tokenIdx != sentenceEndLabelIndex_ and not scoreSpan->score(tokenIdx)) {
            visit(tokenIdx, std::nullopt);
        }
    }
}

Nn::TransitionType LexiconfreeLabelsyncBeamSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const {
    if (nextLabel == sentenceEndLabelIndex_) {
        return Nn::TransitionType::SENTENCE_END;
    }

    bool prevIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), prevLabel);
    bool nextIsNonWord = std::binary_search(nonWordLabelIndices_.begin(), nonWordLabelIndices_.end(), nextLabel);

    if (prevLabel == Nn::invalidLabelIndex) {
        return nextIsNonWord ? Nn::TransitionType::INITIAL_NONWORD : Nn::TransitionType::INITIAL_LABEL;
    }
    if (prevIsNonWord) {
        return nextIsNonWord ? Nn::TransitionType::NONWORD_TO_NONWORD : Nn::TransitionType::NONWORD_TO_LABEL;
    }
    return nextIsNonWord ? Nn::TransitionType::LABEL_TO_NONWORD : Nn::TransitionType::LABEL_TO_LABEL;
}

void LexiconfreeLabelsyncBeamSearch::createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
    // Assume the output labels are stored as lexicon lemma orth and ordered consistently with NN output index
    auto        lemmas                     = lexicon_->lemmas();
    auto const& labelScorer                = labelScorers_.front();
    Score       currentBestScore           = Core::Type<Score>::max;
    Score       currentBestTerminatedScore = Core::Type<Score>::max;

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

        // Create the extension of `hyp` with `tokenIdx`, pre-pruned by score. `score`: the score of the first label
        // scorer if already known, otherwise it is looked up
        auto addExtension = [&](Nn::LabelIndex tokenIdx, std::optional<Score> score) {
            auto const* lemma      = lemmas.first[tokenIdx];
            bool        terminated = false;

            auto transitionType = inferTransitionType(hyp.currentToken, tokenIdx);
            if (tokenIdx == sentenceEndLabelIndex_) {
                terminated = true;
            }

            auto extScore = hyp.score;
            auto extTime  = hyp.trace->time;
            if (labelScorer->scoresTransition(transitionType)) {
                extScore += score ? *score : Nn::lookupScore(scoreSpan, *scoreAccessor, transitionType, tokenIdx);
                extTime = std::max(extTime, scoreTime);
            }

            // Impossible extension, e.g. a label that a sparse view doesn't cover
            if (extScore >= Core::Type<Score>::max) {
                return;
            }

            // Pre-prune based on score before creating extension instance and appending to list
            if (useScorePruning_.front()) {
                Score referenceScore = (pruningStrategyType_ == PruningStrategySeparate and terminated)
                                               ? currentBestTerminatedScore
                                               : currentBestScore;
                if (extScore > referenceScore + scoreThresholds_.front()) {
                    return;
                }
            }
            currentBestScore = std::min(currentBestScore, extScore);
            if (terminated) {
                currentBestTerminatedScore = std::min(currentBestTerminatedScore, extScore);
            }

            extensions_.push_back(
                    {.nextToken      = tokenIdx,
                     .pron           = lemma->pronunciations().first,
                     .score          = extScore,
                     .timeframe      = extTime,
                     .transitionType = transitionType,
                     .baseHypIndex   = hypIndex,
                     .isActive       = not terminated});
        };

        forEachCandidate(scoreSpan, hyp.currentToken, addExtension);
    }
}

void LexiconfreeLabelsyncBeamSearch::updateExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes) {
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

void LexiconfreeLabelsyncBeamSearch::pruneExtensions(size_t scorerIdx, size_t maxBeamSize) {
    PruningParams params{
            .relativeThreshold = scoreThresholds_[scorerIdx],
            .maxBeamSize       = maxBeamSize};

    if (pruningStrategyType_ == PruningStrategyJoint) {
        scorePruning(extensions_, params);
        return;
    }

    auto const* bestExtension = getBestHypothesis(extensions_, HypothesisFilter::Any);
    verify(bestExtension != nullptr);

    auto activeParams           = params;
    activeParams.referenceScore = bestExtension->pruningScore();
    separateScorePruning(extensions_, activeParams, params);
}

void LexiconfreeLabelsyncBeamSearch::prepareNextScoringContexts(size_t scorerIdx) {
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

Core::Status LexiconfreeLabelsyncBeamSearch::buildNewBeamFromExtensions() {
    newBeam_.clear();

    for (auto const& hyp : beam_) {
        if (not hyp.isActive) {
            newBeam_.push_back(hyp);
        }
    }

    for (auto const& extension : extensions_) {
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

void LexiconfreeLabelsyncBeamSearch::openStepStatistics() {
    if (not stepwiseStatisticsChannel_.isOpen() or stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlOpen("search-step-stats") + Core::XmlAttribute("step", currentSearchStep_);
    stepStatisticsOpen_ = true;
}

void LexiconfreeLabelsyncBeamSearch::closeStepStatistics() {
    if (not stepStatisticsOpen_) {
        return;
    }

    stepwiseStatisticsChannel_ << Core::XmlClose("search-step-stats");
    stepStatisticsOpen_ = false;
}

void LexiconfreeLabelsyncBeamSearch::openSearchSteps() {
    if (stepwiseStatisticsChannel_.isOpen()) {
        stepwiseStatisticsChannel_ << Core::XmlOpen("search-steps");
        searchStepsOpen_ = true;
    }
}

void LexiconfreeLabelsyncBeamSearch::closeSearchSteps() {
    if (not searchStepsOpen_) {
        return;
    }
    stepwiseStatisticsChannel_ << Core::XmlClose("search-steps");
    searchStepsOpen_ = false;
}

Core::Status LexiconfreeLabelsyncBeamSearch::closeSearchStepsOnError(Core::Status status) {
    if (not status.ok()) {
        closeSearchSteps();
    }
    return status;
}

void LexiconfreeLabelsyncBeamSearch::logStepStatistics() {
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

    if (stepwiseStatisticsChannel_.isOpen()) {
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

void LexiconfreeLabelsyncBeamSearch::pruneNewBeamByScore() {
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
                if (bestTerminatedHypothesis) {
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

void LexiconfreeLabelsyncBeamSearch::pruneNewBeamBySize() {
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
void LexiconfreeLabelsyncBeamSearch::scorePruning(std::vector<Element>& hypotheses, PruningParams const& pruningParams) {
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

    // Remove elements with score > absoluteThreshold
    hypotheses.erase(
            std::remove_if(
                    hypotheses.begin(),
                    hypotheses.end(),
                    [absoluteThreshold](auto const& hyp) { return hyp.pruningScore() > absoluteThreshold; }),
            hypotheses.end());
}

template<typename Element>
void LexiconfreeLabelsyncBeamSearch::separateScorePruning(
        std::vector<Element>& elements,
        PruningParams const&  activePruningParams,
        PruningParams const&  terminatedPruningParams) {
    if (elements.empty()) {
        return;
    }

    if (not histogramPruningEnabled_ and elements.size() > std::min(activePruningParams.maxBeamSize, terminatedPruningParams.maxBeamSize)) {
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
        auto activeEnd = std::partition(elements.begin(), elements.end(), [](auto const& element) { return element.isActive; });
        // Terminated pool first, so that activeEnd stays valid
        elements.erase(cut(activeEnd, elements.end(), terminatedPruningParams.maxBeamSize), elements.end());
        elements.erase(cut(elements.begin(), activeEnd, activePruningParams.maxBeamSize), activeEnd);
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

    for (auto const& element : elements) {
        size_t const poolIdx = element.isActive ? activeIdx : terminatedIdx;
        ++numElements[poolIdx];

        if (isInfinite(element.score)) {
            continue;
        }

        ++numFiniteScoreElements[poolIdx];
        auto pruningScore    = element.pruningScore();
        lowerScores[poolIdx] = std::min(lowerScores[poolIdx], pruningScore);
        upperScores[poolIdx] = std::max(upperScores[poolIdx], pruningScore);
    }

    for (size_t poolIdx = 0ul; poolIdx < numPools; ++poolIdx) {
        auto const* params = pruningParams[poolIdx];
        bool const  active = poolIdx == activeIdx;

        if (numElements[poolIdx] == 0ul) {
            continue;
        }

        if (numFiniteScoreElements[poolIdx] == 0ul) {
            // No element with finite score is present in this set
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
                // A score threshold cannot separate equal scores, so keep the first maxBeamSize elements in this pool.
                allScoresEqual[poolIdx] = numFiniteScoreElements[poolIdx] > params->maxBeamSize;
                continue;
            }

            if (numFiniteScoreElements[poolIdx] > params->maxBeamSize) {
                histograms[poolIdx]->clear();
                histograms[poolIdx]->setLimits(lowerScores[poolIdx], upperScores[poolIdx]);

                for (auto const& element : elements) {
                    if (element.isActive == active and not isInfinite(element.score)) {
                        *histograms[poolIdx] += element.pruningScore();
                    }
                }

                absoluteThresholds[poolIdx] = std::min(
                        absoluteThresholds[poolIdx],
                        histograms[poolIdx]->quantile(params->maxBeamSize));
            }
        }
    }

    size_t numKept[numPools] = {0ul, 0ul};
    auto   writeIt           = elements.begin();
    for (auto readIt = elements.begin(); readIt != elements.end(); ++readIt) {
        size_t const poolIdx = readIt->isActive ? activeIdx : terminatedIdx;

        bool eraseElement;
        if (pruneAll[poolIdx]) {
            eraseElement = true;
        }
        else if (noPruning[poolIdx]) {
            eraseElement = false;
        }
        else if (readIt->pruningScore() > absoluteThresholds[poolIdx]) {
            eraseElement = true;
        }
        else if (allScoresEqual[poolIdx]) {
            eraseElement = numKept[poolIdx] >= pruningParams[poolIdx]->maxBeamSize;
        }
        else {
            eraseElement = false;
        }

        if (not eraseElement) {
            ++numKept[poolIdx];
            if (writeIt != readIt) {
                *writeIt = std::move(*readIt);
            }
            ++writeIt;
        }
    }

    elements.erase(writeIt, elements.end());
}

void LexiconfreeLabelsyncBeamSearch::recombination() {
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
    tempHypotheses_.reserve(newBeam_.size());

    // Map each unique ScoringContext in `newBeam_` to its hypothesis
    std::unordered_map<RecombinationContext, LabelHypothesis*, RecombinationContextHash> seenScoringContexts;
    for (auto const& hyp : newBeam_) {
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
            if (hyp < *existingHyp) {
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

    newBeam_.swap(tempHypotheses_);
}

size_t LexiconfreeLabelsyncBeamSearch::numActiveHyps() const {
    return std::accumulate(
            newBeam_.begin(),
            newBeam_.end(),
            0ul,
            [](size_t acc, auto const& hyp) { return acc + static_cast<size_t>(hyp.isActive); });
}

}  // namespace Search
