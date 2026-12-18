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

#ifndef NGRAM_LINEAR_SEARCH_HH
#define NGRAM_LINEAR_SEARCH_HH

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include <Am/AcousticModel.hh>
#include <Bliss/CorpusDescription.hh>
#include <Bliss/Lexicon.hh>
#include <Core/Channel.hh>
#include <Core/Parameter.hh>
#include <Core/Statistics.hh>
#include <Core/StopWatch.hh>
#include <Lm/ScaledLanguageModel.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/Types.hh>
#include <Search/Histogram.hh>
#include <Search/LatticeAdaptor.hh>
#include <Search/SearchV2.hh>
#include <Search/Traceback.hh>
#include <Search/Types.hh>
#include <Speech/ModelCombination.hh>

namespace Search {

/**
 * Linear pronunciation decoder for SearchV2, optimized for bigram LMs.
 *
 * The main difference to TreeTimesyncBeamSearch is:
 *
 *   TreeTimesyncBeamSearch:
 *     - search state is a tree state
 *     - LM score is applied at word end
 *     - active recombination key includes LM history
 *
 *   NgramLinearSearch:
 *     - search state is pronunciation + position
 *     - LM score is applied at word start
 *     - within-word recombination key does not need previous LM history
 *
 * After paying LM(prev_word, current_word), the reduced bigram history is just
 * current_word. Thus, inside the current pronunciation, hypotheses with
 * different predecessors but the same current pronunciation/state/scoring
 * context are equivalent.
 *
 * With `num-hmm-states` S > 1 every phoneme is a left-to-right chain of S
 * states. Tied (default), all states read the phoneme's score column; untied
 * (`tie-hmm-states = false`), state j of label a reads column a * S + j. Silence
 * (the blank label) has `num-silence-hmm-states` states and a block of that many
 * columns. The HMM state is part of the hypothesis and of the recombination key.
 *
 * General left-to-right topologies: the sub-configurations `phoneme-topology` (all
 * phonemes) and `silence-topology` (the blank label) each take three cost lists
 * (negative log weights, `inf` = arc absent):
 *   entry-scores       S values: entering the label in state j
 *   exit-scores        S values: leaving the label from state j
 *   transition-scores  S * S values, row-major: state j -> state j' of the same label,
 *                      only j' >= j (loops on the diagonal, skips above it)
 * S is the length of entry-scores. Leaving a label and entering the next one is one
 * transition with exit + LM + entry cost. The costs are added on top of the label
 * scorer's scores, so a transition scorer should not score the same arcs again.
 * Without these lists a label gets the linear chain of num-hmm-states /
 * num-silence-hmm-states with zero costs, i.e. exactly the behaviour from before.
 */
class NgramLinearSearch : public SearchAlgorithmV2 {
public:
    static const Core::ParameterInt   paramMaxBeamSize;
    static const Core::ParameterFloat paramScoreThreshold;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterInt         paramBlankLabelIndex;
    static const Core::ParameterInt         paramNumHmmStates;
    static const Core::ParameterInt         paramNumSilenceHmmStates;
    static const Core::ParameterBool        paramTieHmmStates;
    static const Core::ParameterString      paramEntryScores;
    static const Core::ParameterString      paramExitScores;
    static const Core::ParameterString      paramTransitionScores;
    static const Core::ParameterBool        paramApplySentenceEndScore;
    static const Core::ParameterBool        paramLogStatistics;
    static const Core::ParameterBool        paramLogStepwiseStatistics;

    NgramLinearSearch(Core::Configuration const&);

    // Inherited methods from `SearchAlgorithmV2`

    Speech::ModelCombination::Mode requiredModelCombination() const override;
    Am::AcousticModel::Mode        requiredAcousticModel() const override;
    bool                           setModelCombination(Speech::ModelCombination const& modelCombination) override;
    void                           enterSegment(Bliss::SpeechSegment const* = nullptr) override;
    void                           finishSegment() override;
    void                           putFeature(Nn::DataView const& feature) override;
    void                           putFeatures(Nn::DataView const& features, size_t nTimesteps) override;

    Core::Ref<const Traceback>      getCurrentBestTraceback() const override;
    Core::Ref<const LatticeAdaptor> getCurrentBestWordLattice() const override;
    Core::Ref<const LatticeTrace>   getCurrentBestLatticeTrace() const override;
    Core::Ref<const LatticeTrace>   getCommonPrefix() const override;

    bool decodeStep() override;

protected:
    static constexpr size_t invalidPronunciation = static_cast<size_t>(-1);
    static constexpr size_t invalidState         = static_cast<size_t>(-1);

    struct Pronunciation {
        Bliss::LemmaPronunciation const* lemmaPronunciation;
        Nn::LabelIndex     label;
        const Bliss::SyntacticToken* st;

        Pronunciation()
                : lemmaPronunciation(nullptr),
                  label(Nn::invalidLabelIndex),
        		  st(nullptr) {}

        bool empty() const {
            return label == Nn::invalidLabelIndex;
        }
    };

    /*
     * Left-to-right HMM of one label: costs of entering each state, of leaving the label from
     * each state and of moving from state j to state j' >= j. +inf marks an absent arc.
     */
    struct HmmTopology {
        u32                numStates;
        std::vector<Score> entry;
        std::vector<Score> exit;
        std::vector<Score> transitions;  // numStates x numStates, row-major

        Score transition(u32 from, u32 to) const {
            return transitions[from * numStates + to];
        }

        // Chain of `numStates` states with zero costs: enter the first, loop or move on, leave the last
        static HmmTopology linear(u32 numStates);

        std::string toString() const;
    };

    struct LabelHypothesis {
        Nn::ScoringContextRef scoringContext;
        Nn::LabelIndex                     currentToken;
        u32                                hmmState;  // state within the current label, 0 .. its number of states - 1
        Lm::History                        lmHistory;
        Speech::TimeframeIndex             timeframe;
        Score                              score;
        Score                              acousticScore;
        std::vector<Score>                 subAcousticScores;  // per-sub-scorer breakdown of `acousticScore`, if available
        Core::Ref<LatticeTrace>            trace;

        LabelHypothesis();

        bool operator<(LabelHypothesis const& other) const {
            return score < other.score;
        }

        std::string toString() const;
    };

private:
    size_t maxBeamSize_;
    Score  scoreThreshold_;
    Histogram           scoreHistogram_;

    Nn::LabelIndex      blankLabelIndex_;
    HmmTopology         phonemeTopology_;
    HmmTopology         silenceTopology_;
    u32                 numHmmStates_;         // = phonemeTopology_.numStates
    u32                 numSilenceHmmStates_;  // = silenceTopology_.numStates
    bool                tieHmmStates_;
    size_t              expectedScoreDimension_;  // score columns the HMM layout needs; 0 = not checked

    bool logStatistics_;
    bool logStepwiseStatistics_;
    bool applySentenceEndScore_;

    Bliss::LexiconRef                       lexicon_;
    Core::Ref<Am::AcousticModel>            acousticModel_;
    Core::Ref<Lm::ScaledLanguageModel>      languageModel_;
    Core::Ref<Nn::LabelScorer> labelScorer_;

    Core::Channel debugChannel_;

    std::vector<Pronunciation> pronunciations_;

    std::vector<LabelHypothesis> beam_;
    std::vector<LabelHypothesis> newBeam_;
    std::vector<std::unordered_map<Lm::History, size_t, Lm::History::Hash>> seenHistories_;  // one per HMM state

    std::vector<Nn::ScoringContextRef> scoringContexts_;

    size_t currentSearchStep_;
    bool   finishedSegment_;

    Core::StopWatch initializationTime_;
    Core::StopWatch featureProcessingTime_;
    Core::StopWatch scoringTime_;

    Core::Statistics<u32>              numHypsBeforeRecombination_;
    Core::Statistics<u32>              numHypsAfterRecombination_;
    Core::Statistics<u32>              numHypsAfterPruning_;

    LabelHypothesis const& getBestHypothesis() const;
    LabelHypothesis const& getWorstHypothesis() const;

    void logStatistics() const;

    Nn::TransitionType inferTransitionType(Nn::LabelIndex previous, Nn::LabelIndex next) const;

    Nn::LabelIndex emissionColumn(Nn::LabelIndex label, u32 hmmState) const;
    void           checkScoreDimension(size_t featureSize) const;

    template<class Element>
    void scorePruning(std::vector<Element>& hypotheses, Score relativeThreshold, size_t maxBeamSize);

    HmmTopology readTopology(Core::Configuration const& config, u32 numLinearStates) const;

    void          initializePronunciations();
    Pronunciation createPronunciation(Bliss::LemmaPronunciation const* lemmaPronunciation) const;
};

}  // namespace Search

#endif  // NGRAM_LINEAR_SEARCH_HH