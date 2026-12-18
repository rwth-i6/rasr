/** Copyright 2026 RWTH Aachen University. All rights reserved.
 *
 * Licensed under the RWTH ASR License.
 */

#include "NgramLinearSearch.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

#include <Core/Assertions.hh>
#include <Core/XmlStream.hh>
#include <Search/TracebackHelper.hh>

namespace Search {

namespace {

constexpr Score absentArc = std::numeric_limits<Score>::infinity();

// Whitespace-separated costs; "inf" marks an absent arc. NaN and -inf are rejected.
bool parseCosts(std::string const& text, std::vector<Score>& out) {
    out.clear();
    std::istringstream in(text);
    std::string        token;
    while (in >> token) {
        char*  end   = nullptr;
        double value = std::strtod(token.c_str(), &end);
        if (end == token.c_str() or *end != '\0' or std::isnan(value) or value == -std::numeric_limits<double>::infinity()) {
            return false;
        }
        out.push_back(static_cast<Score>(value));
    }
    return true;
}

}  // namespace

/*
 * ===================
 * === HmmTopology ===
 * ===================
 */

NgramLinearSearch::HmmTopology NgramLinearSearch::HmmTopology::linear(u32 numStates) {
    HmmTopology topology;
    topology.numStates = numStates;
    topology.entry.assign(numStates, absentArc);
    topology.exit.assign(numStates, absentArc);
    topology.transitions.assign(numStates * numStates, absentArc);
    topology.entry.front() = 0.0;
    topology.exit.back()   = 0.0;
    for (u32 j = 0u; j < numStates; ++j) {
        topology.transitions[j * numStates + j] = 0.0;
        if (j + 1u < numStates) {
            topology.transitions[j * numStates + j + 1u] = 0.0;
        }
    }
    return topology;
}

std::string NgramLinearSearch::HmmTopology::toString() const {
    std::stringstream ss;
    ss << numStates << " state(s)";
    for (u32 j = 0u; j < numStates; ++j) {
        ss << "; state " << j << ": entry " << entry[j] << ", exit " << exit[j];
        for (u32 next = j; next < numStates; ++next) {
            if (transition(j, next) != absentArc) {
                ss << ", -> " << next << " " << transition(j, next);
            }
        }
    }
    return ss.str();
}

/*
 * =======================
 * === LabelHypothesis ===
 * =======================
 */

NgramLinearSearch::LabelHypothesis::LabelHypothesis()
        : scoringContext(),
          currentToken(Nn::invalidLabelIndex),
          hmmState(0u),
          lmHistory(),
          timeframe(0),
          score(0.0),
          acousticScore(0.0),
          trace(Core::ref(new LatticeTrace(0, {0.0, 0.0}, {}))) {
}

std::string NgramLinearSearch::LabelHypothesis::toString() const {
    std::stringstream ss;

    ss << "Score: " << score
       << ", AM score: " << acousticScore;
    if (not subAcousticScores.empty()) {
        ss << " (";
        for (size_t i = 0ul; i < subAcousticScores.size(); ++i) {
            if (i > 0ul) {
                ss << ", ";
            }
            ss << "scorer-" << (i + 1ul) << ": " << subAcousticScores[i];
        }
        ss << ")";
    }
    ss << ", total score: " << score
       << ", HMM state: " << hmmState
       << ", timeframe: " << timeframe
       << ", traceback: ";

    auto traceback = trace->performTraceback();
    for (auto& item : *traceback) {
        if (item.pronunciation && item.pronunciation->lemma()) {
            ss << item.pronunciation->lemma()->symbol() << " ";
        }
    }

    return ss.str();
}

/*
 * ==========================
 * === NgramLinearSearch ===
 * ==========================
 */

const Core::ParameterInt NgramLinearSearch::paramMaxBeamSize(
        "max-beam-size",
        "Maximum number of hypotheses in the search beam.",
        Core::Type<Score>::max);

const Core::ParameterFloat NgramLinearSearch::paramScoreThreshold(
        "score-threshold",
        "Prune hypotheses whose score is at least this much worse than the best hypothesis.",
        Core::Type<Score>::max);

const Core::ParameterInt NgramLinearSearch::paramNumHistogramBins(
        "num-histogram-bins",
        "Number of bins for histogram pruning of hypotheses.",
        100);

const Core::ParameterInt NgramLinearSearch::paramBlankLabelIndex(
        "blank-label-index",
        "Index of the blank label in the lexicon. Can also be inferred from lexicon if it has a lemma with `special='blank'`. If not set, the search will not use blank.",
        Nn::invalidLabelIndex);

const Core::ParameterInt NgramLinearSearch::paramNumHmmStates(
        "num-hmm-states",
        "Number of left-to-right HMM states per phoneme, all emitting the phoneme's label. Each state loops (label-loop score) "
        "or moves on (label-to-label score). A phoneme is left, and the LM scores the next one, only from its last state. "
        "With more than one state a segment must end in a last state and a phoneme may directly follow itself. "
        "Silence (blank) uses num-silence-hmm-states instead.",
        1, 1);

const Core::ParameterInt NgramLinearSearch::paramNumSilenceHmmStates(
        "num-silence-hmm-states",
        "Number of left-to-right HMM states of silence (the blank label). Silence can only be left from its last state.",
        1, 1);

const Core::ParameterBool NgramLinearSearch::paramTieHmmStates(
        "tie-hmm-states",
        "Whether all HMM states of a label share its score column (same emission score). If false, state j of label a reads column "
        "a * num-hmm-states + j (phoneme-major). Silence gets a block of num-silence-hmm-states columns at its index, "
        "shifting the columns of all later labels accordingly.",
        true);

const Core::ParameterString NgramLinearSearch::paramEntryScores(
        "entry-scores",
        "Topology (in the sub-configurations phoneme-topology and silence-topology): costs (negative log weights, inf = absent) of "
        "entering the label in each of its states; the number of values is the number of states. Empty: linear chain of "
        "num-hmm-states / num-silence-hmm-states states.",
        "");

const Core::ParameterString NgramLinearSearch::paramExitScores(
        "exit-scores",
        "Topology: costs of leaving the label from each of its states (inf = absent).",
        "");

const Core::ParameterString NgramLinearSearch::paramTransitionScores(
        "transition-scores",
        "Topology: costs of moving from state j to state j' of the same label, num-states x num-states values in row-major order "
        "(j' >= j only; the diagonal holds the loops, values above it the forward and skip arcs, inf = absent).",
        "");

const Core::ParameterBool NgramLinearSearch::paramApplySentenceEndScore(
        "apply-sentence-end-score",
        "Add the LM sentence-end score to every final hypothesis at the segment end (as the tree search does).",
        false);

const Core::ParameterBool NgramLinearSearch::paramLogStatistics(
        "log-statistics",
        "Log statistics about the beam and the timing at the end of every search step.",
        false);

const Core::ParameterBool NgramLinearSearch::paramLogStepwiseStatistics(
        "log-stepwise-statistics",
        "Log statistics about the beam at every search step.",
        false);

NgramLinearSearch::NgramLinearSearch(Core::Configuration const& config)
        : Core::Component(config),
          SearchAlgorithmV2(config),
          maxBeamSize_(paramMaxBeamSize(config)),
          scoreThreshold_(paramScoreThreshold(config)),
          scoreHistogram_(paramNumHistogramBins(config)),
          blankLabelIndex_(paramBlankLabelIndex(config)),
          phonemeTopology_(readTopology(select("phoneme-topology"), paramNumHmmStates(config))),
          silenceTopology_(readTopology(select("silence-topology"), paramNumSilenceHmmStates(config))),
          numHmmStates_(phonemeTopology_.numStates),
          numSilenceHmmStates_(silenceTopology_.numStates),
          tieHmmStates_(paramTieHmmStates(config)),
          expectedScoreDimension_(0ul),
          logStatistics_(paramLogStatistics(config)),
          logStepwiseStatistics_(paramLogStepwiseStatistics(config)),
          applySentenceEndScore_(paramApplySentenceEndScore(config)),
          lexicon_(),
          acousticModel_(),
          languageModel_(),
          labelScorer_(),
          debugChannel_(config, "debug"),
          pronunciations_(),
          beam_(),
          newBeam_(),
          seenHistories_(std::max(numHmmStates_, numSilenceHmmStates_)),
          scoringContexts_(),
          currentSearchStep_(0ul),
          finishedSegment_(false),
          initializationTime_(),
          featureProcessingTime_(),
          scoringTime_(),
          numHypsBeforeRecombination_("num-hyps-before-recombination"),
          numHypsAfterRecombination_("num-hyps-after-recombination"),
          numHypsAfterPruning_("num-hyps-after-pruning") {}

Speech::ModelCombination::Mode NgramLinearSearch::requiredModelCombination() const {
    return Speech::ModelCombination::useLabelScorer | Speech::ModelCombination::useLexicon | Speech::ModelCombination::useAcousticModel | Speech::ModelCombination::useLanguageModel;
}

Am::AcousticModel::Mode NgramLinearSearch::requiredAcousticModel() const {
    return Am::AcousticModel::noEmissions;
}

bool NgramLinearSearch::setModelCombination(Speech::ModelCombination const& modelCombination) {
    lexicon_            = modelCombination.lexicon();
    labelScorer_       = modelCombination.labelScorers()[0];
    acousticModel_      = modelCombination.acousticModel();
    languageModel_      = modelCombination.languageModel();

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

    initializePronunciations();

    log() << "Use " << numHmmStates_ << " HMM state(s) per phoneme and " << numSilenceHmmStates_ << " for silence"
          << (tieHmmStates_ ? "" : " with untied emissions");
    log() << "Phoneme topology: " << phonemeTopology_.toString();
    log() << "Silence topology: " << silenceTopology_.toString();

    // The layout fixes the number of score columns once there is more than one state
    if (numHmmStates_ > 1 or numSilenceHmmStates_ > 1 or not tieHmmStates_) {
        size_t numLabels = blankLabelIndex_ != Nn::invalidLabelIndex ? blankLabelIndex_ + 1ul : 0ul;
        for (auto const& pron : pronunciations_) {
            numLabels = std::max(numLabels, static_cast<size_t>(pron.label) + 1ul);
        }
        expectedScoreDimension_ = tieHmmStates_ ? numLabels : numLabels * numHmmStates_;
        if (not tieHmmStates_ and blankLabelIndex_ != Nn::invalidLabelIndex) {
            expectedScoreDimension_ = expectedScoreDimension_ + numSilenceHmmStates_ - numHmmStates_;
        }
        log() << "Expect " << expectedScoreDimension_ << " score columns per frame";
    }

    return true;
}

void NgramLinearSearch::enterSegment(Bliss::SpeechSegment const* segment) {
    if (logStatistics_) {
    	initializationTime_.reset();
    	featureProcessingTime_.reset();
    	scoringTime_.reset();
    	numHypsBeforeRecombination_.clear();
    	numHypsAfterRecombination_.clear();
    	numHypsAfterPruning_.clear();
    }

    initializationTime_.start();

    labelScorer_->reset();

    // Reset beam to a single empty hypothesis
    beam_.clear();
    beam_.push_back(LabelHypothesis());
    beam_.front().scoringContext = labelScorer_->getInitialScoringContext();
    beam_.front().lmHistory = languageModel_->startHistory();

    currentSearchStep_ = 0ul;
    finishedSegment_   = false;

    initializationTime_.stop();
    if (segment != nullptr) {
        languageModel_->setSegment(segment);
        for (auto& hyp : beam_) {
            hyp.lmHistory = languageModel_->startHistory();
        }
    }
}

void NgramLinearSearch::finishSegment() {
    featureProcessingTime_.start();
    labelScorer_->signalNoMoreFeatures();
    featureProcessingTime_.stop();
    decodeManySteps();

    // Only a hypothesis in a state its label can be left from can end the segment, and it pays that exit
    auto exitScore = [this](LabelHypothesis const& hyp) -> Score {
        if (hyp.currentToken == Nn::invalidLabelIndex) {
            return 0.0;
        }
        return (hyp.currentToken == blankLabelIndex_ ? silenceTopology_ : phonemeTopology_).exit[hyp.hmmState];
    };
    auto unfinished = [&](LabelHypothesis const& hyp) {
        return exitScore(hyp) == absentArc;
    };
    if (std::all_of(beam_.begin(), beam_.end(), unfinished)) {
        warning() << "No hypothesis ends in a state its label can be left from; keeping all " << beam_.size() << " hypotheses";
    }
    else {
        beam_.erase(std::remove_if(beam_.begin(), beam_.end(), unfinished), beam_.end());
        for (auto& hyp : beam_) {
            Score const cost = exitScore(hyp);
            if (cost != 0.0) {  // zero for the linear chains, which then stay bitwise unchanged
                hyp.score += cost;
                hyp.acousticScore += cost;
                hyp.trace->score.acoustic += cost;
            }
        }
    }

    if (applySentenceEndScore_) {
        for (auto& hyp : beam_) {
            Score const cost = languageModel_->sentenceEndScore(hyp.lmHistory);
            hyp.score += cost;
            hyp.trace->score.lm += cost;
        }
    }

    finishedSegment_ = true;
    if (logStatistics_) {
    	logStatistics();
    }
}

void NgramLinearSearch::putFeature(Nn::DataView const& feature) {
    checkScoreDimension(feature.size());
    featureProcessingTime_.start();
    labelScorer_->addInput(feature);
    featureProcessingTime_.stop();
}

void NgramLinearSearch::putFeatures(Nn::DataView const& features, size_t nTimesteps) {
    if (nTimesteps > 0ul) {
        checkScoreDimension(features.size() / nTimesteps);
    }
    featureProcessingTime_.start();
    labelScorer_->addInputs(features, nTimesteps);
    featureProcessingTime_.stop();
}

Core::Ref<const Traceback> NgramLinearSearch::getCurrentBestTraceback() const {
    return getBestHypothesis().trace->performTraceback();
}

Core::Ref<const LatticeAdaptor> NgramLinearSearch::getCurrentBestWordLattice() const {
    auto& bestHypothesis = getBestHypothesis();
    LatticeTrace endTrace(bestHypothesis.trace, 0, bestHypothesis.trace->time + 1, bestHypothesis.trace->score, {});

    for (size_t hypIdx = 1ul; hypIdx < beam_.size(); ++hypIdx) {
        auto& hyp = beam_[hypIdx];
        auto siblingTrace = Core::ref(new LatticeTrace( hyp.trace, 0, hyp.trace->time, hyp.trace->score, {}));
        endTrace.appendSiblingToChain(siblingTrace);
    }

    return endTrace.buildWordLattice(lexicon_);
}

Core::Ref<const LatticeTrace> NgramLinearSearch::getCurrentBestLatticeTrace() const {
    return getBestHypothesis().trace;
}

// no-op
Core::Ref<const LatticeTrace> NgramLinearSearch::getCommonPrefix() const {
    return Core::ref(new LatticeTrace(0, {0.0, 0.0}, {}));
}

bool NgramLinearSearch::decodeStep() {
    if (finishedSegment_) {
        return false;
    }

    if (beam_.empty()) {
        return false;
    }

    if (logStepwiseStatistics_) {
        clog() << Core::XmlOpen("search-step-stats");
    }

    /*
     * Collect one scoring context per active hypothesis.
     */
    scoringContexts_.clear();
    scoringContexts_.reserve(beam_.size());

    for (auto const& hyp : beam_) {
        scoringContexts_.push_back(hyp.scoringContext);
    }

    scoringTime_.start();
    auto scoreAccessors = labelScorer_->getScoreAccessors(scoringContexts_);
    scoringTime_.stop();

    newBeam_.clear();
    for (auto& seen : seenHistories_) {
        seen.clear();
    }

    size_t numHypsBeforeRecombination = 0ul;

    Score bestNewScore = Core::Type<Score>::max;

    //log() << "timestep " << currentSearchStep_;
    for (size_t hypIndex = 0ul; hypIndex < beam_.size(); ++hypIndex) {
        LabelHypothesis const& hyp = beam_[hypIndex];

        auto const& scoreAccessor = scoreAccessors[hypIndex];

        if (!scoreAccessor) {
            continue;
        }

        bool const         started   = hyp.currentToken != Nn::invalidLabelIndex;
        bool const         inSilence = started and hyp.currentToken == blankLabelIndex_;
        HmmTopology const& topology  = inSilence ? silenceTopology_ : phonemeTopology_;
        // Cost of leaving the current label from the current state (nothing to leave before the first label)
        Score const exitScore = started ? topology.exit[hyp.hmmState] : Score(0.0);

        /*
         * Extend `hyp` by `pron` via `transitionType` into HMM state `nextState` at topology cost `topologyScore`.
         * `entersLemma` is false for the arcs inside the current label (loops, forward and skip arcs), which
         * start no new lemma, so they are neither scored by the LM nor open a new traceback item.
         */
        auto expand = [&](Pronunciation const& pron, Nn::TransitionType transitionType, u32 nextState, bool entersLemma, Score topologyScore) {
            Nn::LabelIndex nextToken = pron.label;

            Lm::History newLmHistory = hyp.lmHistory;
            Score lmScore = 0.0;

            // Add LM-score and update LM-history if we predict a new label (and don't have a loop)
            if (entersLemma) {
                // get LM score
                lmScore += languageModel_->score(newLmHistory, pron.st);

                // update the LM history with the new token
                newLmHistory = languageModel_->extendedHistory(newLmHistory, pron.st);
            }

            Score amScore = 0.0;
            Speech::TimeframeIndex timeframe = hyp.timeframe;
            std::optional<std::vector<Score>> amSubScores;

            if (labelScorer_->scoresTransition(transitionType)) {
                Nn::LabelIndex column = emissionColumn(nextToken, nextState);
                amScore += (*scoreAccessor)->getScore(transitionType, column);
                timeframe = std::max(timeframe, (*scoreAccessor)->getTime());
                amSubScores = (*scoreAccessor)->getSubScores(transitionType, column);
            }

            // The topology replaces the transition scorer, so its costs count as acoustic like those did
            amScore += topologyScore;

            Score newScore = hyp.score + amScore + lmScore;

            if (scoreThreshold_ != Core::Type<Score>::max and newScore > bestNewScore + scoreThreshold_) {
                return;
            }
            bestNewScore = std::min(bestNewScore, newScore);

            ++numHypsBeforeRecombination;

            // The LM history fixes the current lemma, the HMM state is the only other thing two hypotheses can differ in
            auto [it, inserted] = seenHistories_[nextState].try_emplace(newLmHistory, newBeam_.size());

            if (not inserted) {
                LabelHypothesis const& existingHyp = newBeam_[it->second];

                if (newScore >= existingHyp.score) {
                    return;
                }
            }

            LabelHypothesis newHyp;
            newHyp.scoringContext = labelScorer_->extendedScoringContext(
                                                hyp.scoringContext,
                                                nextToken,
                                                transitionType);

            newHyp.currentToken    = nextToken;
            newHyp.hmmState        = nextState;
            newHyp.timeframe       = timeframe;
            newHyp.score           = newScore;
            newHyp.acousticScore   = hyp.acousticScore + amScore;
            newHyp.lmHistory       = newLmHistory;

            if (amSubScores) {
                newHyp.subAcousticScores = hyp.subAcousticScores;
                if (newHyp.subAcousticScores.empty()) {
                    newHyp.subAcousticScores.assign(amSubScores->size(), 0.0);
                }
                verify(newHyp.subAcousticScores.size() == amSubScores->size());
                for (size_t i = 0ul; i < amSubScores->size(); ++i) {
                    newHyp.subAcousticScores[i] += (*amSubScores)[i];
                }
            }
            else {
                newHyp.subAcousticScores = hyp.subAcousticScores;
            }

            Core::Ref<LatticeTrace> predecessor;
            if (entersLemma) {
                predecessor = hyp.trace;
            }
            else {
                predecessor = hyp.trace->predecessor;
            }

            newHyp.trace = Core::ref(new LatticeTrace(
                predecessor,
                pron.lemmaPronunciation,
                newHyp.timeframe + 1,
                {newHyp.acousticScore, newHyp.score - newHyp.acousticScore},
                {}));
            newHyp.trace->subAcousticScores = newHyp.subAcousticScores;

            if (inserted) {
                newBeam_.push_back(std::move(newHyp));
            }
            else {
                newBeam_[it->second] = std::move(newHyp);
            }
        };

        for (size_t pronIndex = 0ul; pronIndex < pronunciations_.size(); ++pronIndex) {
            Pronunciation const& pron = pronunciations_[pronIndex];

            if (pron.empty()) {
                continue;
            }

            Nn::LabelIndex nextToken = pron.label;

            if (started and nextToken == hyp.currentToken) {
                // Arcs inside the current label: the loop first, then forward and skip arcs
                for (u32 nextState = hyp.hmmState; nextState < topology.numStates; ++nextState) {
                    Score const cost = topology.transition(hyp.hmmState, nextState);
                    if (cost == absentArc) {
                        continue;
                    }
                    Nn::TransitionType type = nextState == hyp.hmmState
                                                      ? (inSilence ? Nn::TransitionType::BLANK_LOOP : Nn::TransitionType::LABEL_LOOP)
                                                      : (inSilence ? Nn::TransitionType::BLANK_TO_BLANK : Nn::TransitionType::LABEL_TO_LABEL);
                    expand(pron, type, nextState, false, cost);
                }
                // Leaving the phoneme into the same phoneme again. With one state this is indistinguishable from a
                // loop, so a repeated phoneme only exists for more than one state; silence never repeats.
                if (not inSilence and numHmmStates_ > 1 and exitScore != absentArc) {
                    for (u32 nextState = 0u; nextState < numHmmStates_; ++nextState) {
                        if (phonemeTopology_.entry[nextState] != absentArc) {
                            expand(pron, Nn::TransitionType::LABEL_TO_LABEL, nextState, true, exitScore + phonemeTopology_.entry[nextState]);
                        }
                    }
                }
                continue;
            }

            // A label can only be left from a state with an exit
            if (exitScore == absentArc) {
                continue;
            }

            HmmTopology const& nextTopology = nextToken == blankLabelIndex_ ? silenceTopology_ : phonemeTopology_;
            for (u32 nextState = 0u; nextState < nextTopology.numStates; ++nextState) {
                if (nextTopology.entry[nextState] != absentArc) {
                    expand(pron, inferTransitionType(hyp.currentToken, nextToken), nextState, true, exitScore + nextTopology.entry[nextState]);
                }
            }
        }
    }

    if (newBeam_.empty()) {
        if (logStepwiseStatistics_) {
            clog() << Core::XmlClose("search-step-stats");
        }
        return false;
    }

    if (logStatistics_) {
    	numHypsBeforeRecombination_ += numHypsBeforeRecombination;

    	if (logStepwiseStatistics_) {
        	clog() << Core::XmlFull("num-hyps-before-recombination", numHypsBeforeRecombination);
    	}

    	// Recombination was already done online while creating newBeam_
    	numHypsAfterRecombination_ += newBeam_.size();

    	if (logStepwiseStatistics_) {
        	clog() << Core::XmlFull("num-hyps-after-recombination", newBeam_.size());
    	}
    }

    scorePruning(newBeam_, scoreThreshold_, maxBeamSize_);

    if (logStatistics_) {

       numHypsAfterPruning_ += newBeam_.size();

    	if (logStepwiseStatistics_) {
        	clog() << Core::XmlFull("num-hyps-after-pruning", newBeam_.size());
    	}

    }

    beam_.swap(newBeam_);


    if (debugChannel_.isOpen()) {
        std::stringstream ss;

        for (size_t hypIdx = 0ul; hypIdx < beam_.size(); ++hypIdx) {
            ss << "Hypothesis " << hypIdx + 1ul << ": " << beam_[hypIdx].toString() << "\n";
        }

        ss << "\n";
        debugChannel_ << ss.str();
    }

    if (logStepwiseStatistics_) {
        clog() << Core::XmlFull("active-hyps", beam_.size());
        clog() << Core::XmlFull("best-hyp-score", getBestHypothesis().score);
        clog() << Core::XmlFull("worst-hyp-score", getWorstHypothesis().score);
        clog() << Core::XmlClose("search-step-stats");
    }

    ++currentSearchStep_;

    return true;
}


/*
 * ============================================================================
 * Pronunciation initialization
 * ============================================================================
 */

NgramLinearSearch::HmmTopology NgramLinearSearch::readTopology(Core::Configuration const& config, u32 numLinearStates) const {
    std::string const name = config.getSelection();
    std::vector<Score> entry, exit, transitions;
    if (not parseCosts(paramEntryScores(config), entry) or not parseCosts(paramExitScores(config), exit) or
        not parseCosts(paramTransitionScores(config), transitions)) {
        criticalError() << name << ": costs must be numbers or inf (no nan, no -inf)";
    }
    if (entry.empty()) {
        if (not exit.empty() or not transitions.empty()) {
            criticalError() << name << ": exit-scores and transition-scores need entry-scores";
        }
        return HmmTopology::linear(numLinearStates);
    }

    u32 const numStates = entry.size();
    if (numLinearStates != 1u and numLinearStates != numStates) {
        criticalError() << name << " has " << numStates << " states, but the number of HMM states is set to " << numLinearStates;
    }
    if (exit.size() != numStates or transitions.size() != numStates * numStates) {
        criticalError() << name << ": " << numStates << " entry costs need " << numStates << " exit costs and " << numStates * numStates
                        << " transition costs, got " << exit.size() << " and " << transitions.size();
    }

    HmmTopology topology;
    topology.numStates   = numStates;
    topology.entry       = std::move(entry);
    topology.exit        = std::move(exit);
    topology.transitions = std::move(transitions);

    // Left to right: no arc back to an earlier state. And some exit must be reachable from some entry.
    std::vector<bool> reachable(numStates);
    bool              canFinish = false;
    for (u32 j = 0u; j < numStates; ++j) {
        for (u32 previous = 0u; previous < j; ++previous) {
            if (topology.transition(j, previous) != absentArc) {
                criticalError() << name << ": arc from state " << j << " back to state " << previous << " (only left-to-right arcs)";
            }
            reachable[j] = reachable[j] or (reachable[previous] and topology.transition(previous, j) != absentArc);
        }
        reachable[j] = reachable[j] or topology.entry[j] != absentArc;
        canFinish    = canFinish or (reachable[j] and topology.exit[j] != absentArc);
    }
    if (not canFinish) {
        criticalError() << name << ": no exit is reachable from an entry";
    }
    return topology;
}

void NgramLinearSearch::initializePronunciations() {
    pronunciations_.clear();

    auto lemmas = lexicon_->lemmaPronunciations();

    for (auto it = lemmas.first; it != lemmas.second; ++it) {
        Bliss::LemmaPronunciation const* lemmaPronunciation = *it;

        Pronunciation pron = createPronunciation(lemmaPronunciation);

        if (!pron.empty()) {
            pronunciations_.push_back(pron);
        }
    }

    log() << "Initialized " << pronunciations_.size() << " linear pronunciations.";
}

NgramLinearSearch::Pronunciation NgramLinearSearch::createPronunciation(Bliss::LemmaPronunciation const* lemmaPronunciation) const {
    Pronunciation result;
    result.lemmaPronunciation = lemmaPronunciation;

    Bliss::Pronunciation const* blissPron = lemmaPronunciation->pronunciation();

    if (!blissPron or blissPron->length() == 0) {
        return result;
    }

    Bliss::Lemma const* lemma = lemmaPronunciation->lemma();
    Bliss::SyntacticTokenSequence const sts = lemma->syntacticTokenSequence();
    result.st = sts.front();


    Am::Phonology const& phonology = *(acousticModel_->phonology());

    require(blissPron->length() == 1);

    for (u32 phone = 0; phone < blissPron->length(); ++phone) {
        u16 boundary = 0;
        if (phone == 0) {
            boundary |= Am::Allophone::isInitialPhone;
        }
        if (phone + 1 == blissPron->length()) {
            boundary |= Am::Allophone::isFinalPhone;
        }
        Am::Allophone allophone(phonology(*blissPron, phone), boundary);
        Am::Allophone const* allo = acousticModel_->allophoneAlphabet()->allophone(allophone);
        verify(allo);

        Am::ClassicHmmTopology const* topology = acousticModel_->hmmTopology((*blissPron)[phone]);
        verify(topology);
        int nPhoneStates = topology->nPhoneStates();
        int nSubStates   = topology->nSubStates();
        //verify(nPhoneStates > 0);
        //verify(nSubStates > 0);
        require(nPhoneStates == 1);
        require(nSubStates == 1);

       // for (int state = 0; state < nPhoneStates; ++state) {
        //    for (int subState = 0; subState < nSubStates; ++subState) {
        //	Am::AllophoneState alloState = acousticModel_->allophoneStateAlphabet()->allophoneState(allo, state);
        	Am::AllophoneState alloState = acousticModel_->allophoneStateAlphabet()->allophoneState(allo, 0);
        	Nn::LabelIndex label = acousticModel_->emissionIndex(alloState);
        	result.label = label;
        //    }
        //}
    }

    return result;
}



NgramLinearSearch::LabelHypothesis const& NgramLinearSearch::getBestHypothesis() const {
    verify(!beam_.empty());

    return *std::min_element(beam_.begin(), beam_.end());
}

NgramLinearSearch::LabelHypothesis const& NgramLinearSearch::getWorstHypothesis() const {
    verify(!beam_.empty());

    return *std::max_element(beam_.begin(), beam_.end());
}

void NgramLinearSearch::logStatistics() const {
    clog() << Core::XmlOpen("timing-statistics") + Core::XmlAttribute("unit", "milliseconds");
    clog() << Core::XmlOpen("initialization-time") << initializationTime_.elapsedMilliseconds() << Core::XmlClose("initialization-time");
    clog() << Core::XmlOpen("feature-processing-time") << featureProcessingTime_.elapsedMilliseconds() << Core::XmlClose("feature-processing-time");
    clog() << Core::XmlOpen("scoring-time") << scoringTime_.elapsedMilliseconds() << Core::XmlClose("scoring-time");
    clog() << Core::XmlClose("timing-statistics");
    numHypsBeforeRecombination_.write(clog());
    numHypsAfterRecombination_.write(clog());
    numHypsAfterPruning_.write(clog());
}

Nn::TransitionType NgramLinearSearch::inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const {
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
        else if (prevLabel == nextLabel) {
            return Nn::TransitionType::LABEL_LOOP;
        }
        else {
            return Nn::TransitionType::LABEL_TO_LABEL;
        }
    }
}

Nn::LabelIndex NgramLinearSearch::emissionColumn(Nn::LabelIndex label, u32 hmmState) const {
    if (tieHmmStates_) {
        return label;
    }
    if (label <= blankLabelIndex_) {
        return label * numHmmStates_ + hmmState;
    }
    // Labels after silence are shifted by the size difference of its block
    return label * numHmmStates_ + hmmState + numSilenceHmmStates_ - numHmmStates_;
}

void NgramLinearSearch::checkScoreDimension(size_t featureSize) const {
    if (expectedScoreDimension_ != 0ul and featureSize != expectedScoreDimension_) {
        criticalError() << "Scores have " << featureSize << " columns per frame, but " << numHmmStates_ << " HMM state(s) per phoneme and "
                        << numSilenceHmmStates_ << " for silence with " << (tieHmmStates_ ? "tied" : "untied") << " emissions need "
                        << expectedScoreDimension_;
    }
}

template<class Element>
void NgramLinearSearch::scorePruning(std::vector<Element>& hypotheses, Score relativeThreshold, size_t maxBeamSize) {
    if (hypotheses.size() <= maxBeamSize && relativeThreshold == Core::Type<Score>::max) {
        // Neither relative score pruning nor max beam size pruning triggers
        return;
    }

    // Find ranges for score histogram and setting absolute threshold.
    // Only finite scores are considered: +inf hypotheses (e.g. from forbidden self-loops)
    // would make upperScore = +inf, causing scale_ = 0 in the histogram and a NaN quantile.
    // Non-finite hypotheses are pruned by any finite absolute threshold anyway.
    Score lowerScore = Core::Type<Score>::max;
    Score upperScore = Core::Type<Score>::min;

    for (auto const& hyp : hypotheses) {
        if (std::isfinite(hyp.score)) {
            lowerScore = std::min(lowerScore, hyp.score);
            upperScore = std::max(upperScore, hyp.score);
        }
    }

    if (lowerScore >= upperScore) {
        // All scores are non-finite or equal; just truncate to the beam limit.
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
            if (std::isfinite(hyp.score)) {
                scoreHistogram_ += hyp.score;
            }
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

template void NgramLinearSearch::scorePruning(std::vector<NgramLinearSearch::LabelHypothesis>&, Score, size_t);


}  // namespace Search