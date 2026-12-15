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

#ifndef TREE_LABELSYNC_BEAM_SEARCH_HH
#define TREE_LABELSYNC_BEAM_SEARCH_HH

#include <optional>

#include <Bliss/Lexicon.hh>
#include <Core/Channel.hh>
#include <Core/Parameter.hh>
#include <Core/StopWatch.hh>
#include <Nn/LabelScorer/DataView.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/Histogram.hh>
#include <Search/PersistentStateTree.hh>
#include <Search/SearchV2.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>

namespace Search {

/*
 * Simple label synchronous beam search algorithm on a search tree built by the AedTreeBuilder.
 * Uses a sentence-end symbol to terminate hypotheses.
 * At a word end, a language model score is added to the hypothesis score,
 * if no language model should be used, the LM-scale has to be set to 0.0.
 * Supports global or separate pruning of within-word and word-end hypotheses
 * by max beam-size and by score difference to the best hypothesis.
 * Uses one or more LabelScorers for context initialization/extension and scoring.
 * The LabelScorers are applied one after another with intermediate pruning in-between.
 * The sentence-end label index is retrieved from the lexicon to ensure consistency with the label index used for the search tree.
 */
class TreeLabelsyncBeamSearch : public SearchAlgorithmV2 {
public:
    static const Core::ParameterIntVector   paramMaxBeamSizes;
    static const Core::ParameterInt         paramMaxWordEndBeamSize;
    static const Core::ParameterFloatVector paramScoreThresholds;
    static const Core::ParameterFloat       paramWordEndScoreThreshold;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterBool        paramEnableHistogramPruning;
    static const Core::ParameterInt         paramCacheCleanupInterval;
    static const Core::ParameterFloat       paramLengthNormScale;
    static const Core::ParameterFloat       paramMaxLabelsPerTimestep;
    static const Core::ParameterInt         paramMaxLabelsLowerBound;
    static const Core::ParameterInt         paramMaxLabelsUpperBound;
    static const Core::Choice               choicePruningStrategyType;
    static const Core::ParameterChoice      paramPruningStrategyType;
    static const Core::Choice               choiceRecombinationMode;
    static const Core::ParameterChoice      paramRecombinationMode;
    static const Core::ParameterBool        paramSentenceEndFallBack;

    TreeLabelsyncBeamSearch(Core::Configuration const&);

    // Inherited methods from `SearchAlgorithmV2`

    Speech::ModelCombination::Mode  requiredModelCombination() const override;
    Am::AcousticModel::Mode         requiredAcousticModel() const override;
    bool                            setModelCombination(Speech::ModelCombination const& modelCombination) override;
    Core::Status                    enterSegment(Bliss::SpeechSegment const* = nullptr) override;
    Core::Status                    finishSegment() override;
    Core::Status                    putFeature(Nn::DataView const& feature) override;
    Core::Status                    putFeatures(Nn::DataView const& features, size_t nTimesteps) override;
    Core::Ref<const Traceback>      getCurrentBestTraceback() const override;
    Core::Ref<const LatticeAdaptor> getCurrentBestWordLattice() const override;
    Core::Ref<const LatticeTrace>   getCurrentBestLatticeTrace() const override;
    Core::Ref<const LatticeTrace>   getCommonPrefix() const override;
    Core::Expected<bool>            decodeStep() override;

protected:
    /*
     * Possible extension for some label hypothesis in the beam
     */
    struct WithinWordExtensionCandidate {
        Nn::LabelIndex         nextToken;       // Proposed token to extend the hypothesis with
        StateId                nextState;       // State in the search tree of this extension
        Search::TimeframeIndex timeframe;       // Timestamp of `nextToken` for traceback
        Score                  score;           // Would-be total score of the full hypothesis after extension
        Nn::TransitionType     transitionType;  // Type of transition toward `nextToken`
        size_t                 baseHypIndex;    // Index of base hypothesis in beam

        inline Score pruningScore() const {
            return score;
        }

        bool operator<(WithinWordExtensionCandidate const& other) const {
            return score < other.score;
        }
    };

    struct WordEndExtensionCandidate {
        Bliss::LemmaPronunciation const* pron;             // Proposed lemma pronunciation
        StateId                          rootState;        // Proposed root-state to transition to
        Score                            score;            // Would-be total score of the full hypothesis after LM score contribution
        Search::TimeframeIndex           timeframe;        // Timestamp of `nextToken` for traceback
        Nn::TransitionType               transitionType;   // Type of transition towward `rootState`
        size_t                           baseHypIndex;     // Index of base hypothesis in beam
        bool                             isActive;         // Indicates whether the base hypothesis has not produced a sentence-end label yet
        Lm::History                      lmPrefixHistory;  // LM history of the base hypothesis extended by all but the last syntactic token of `pron` (only set if active)

        inline Score pruningScore() const {
            return score;
        }

        bool operator<(WordEndExtensionCandidate const& other) const {
            return score < other.score;
        }
    };

    /*
     * Struct containing all information about a single hypothesis in the beam
     */
    struct LabelHypothesis {
        std::vector<Nn::ScoringContextRef> scoringContexts;  // Context to compute scores based on this hypothesis
        Nn::LabelIndex                     currentToken;     // Most recent token in associated label sequence (useful to infer transition type)
        StateId                            currentState;     // Current state in the search tree
        Lm::History                        lmHistory;        // Language model history
        Speech::TimeframeIndex             timeframe;        // Timeframe of current token
        size_t                             length;           // Number of tokens in hypothesis for length normalization
        Score                              score;            // Full score of the hypothesis
        Score                              scaledScore;      // Length-normalized score of hypothesis
        Core::Ref<LatticeTrace>            trace;            // Associated trace for traceback or lattice building of hypothesis
        bool                               isActive;         // Indicates whether the hypothesis has not produced a sentence-end label yet

#ifdef SEARCHV2_DEBUG
        std::vector<Nn::LabelIndex>         tokenSequence;     // Full sequence of predicted tokens for debugging purposes
        std::vector<Score>                  tokenScoreDeltas;  // Score contribution of each token in `tokenSequence` for debugging purposes
        std::vector<Speech::TimeframeIndex> tokenTimeframes;   // Timeframe of each token in `tokenSequence` for debugging purposes
#endif

        LabelHypothesis();

        // Within-word constructor from base and within-word extension
        LabelHypothesis(LabelHypothesis const& base, WithinWordExtensionCandidate const& extension, std::vector<Nn::ScoringContextRef> const& newScoringContexts, float lengthNormScale);

        // Word-end constructor from base and word-end extension
        LabelHypothesis(LabelHypothesis const& base, WordEndExtensionCandidate const& extension, Lm::History const& newLmHistory, float lengthNormScale);

        inline Score pruningScore() const {
            return scaledScore;
        }

        bool operator<(LabelHypothesis const& other) const {
            return scaledScore < other.scaledScore;
        }
        bool operator>(LabelHypothesis const& other) const {
            return scaledScore > other.scaledScore;
        }

        /*
         * Get string representation for debugging
         */
        std::string toString() const;
    };

private:
    enum class HypothesisFilter {
        Active,
        Terminated,
        Any,
    };

    /*
     * `referenceScore` is the score that `relativeThreshold` is applied relative to.
     * If unset, the best score within the pruned set is used. In `separateScorePruning`
     * this is the best score within the respective pool.
     */
    struct PruningParams {
        Score                relativeThreshold;
        size_t               maxBeamSize;
        std::optional<Score> referenceScore = std::nullopt;
    };

    std::vector<size_t> maxBeamSizes_;
    size_t              maxWordEndBeamSize_;
    std::vector<bool>   useScorePruning_;
    std::vector<Score>  scoreThresholds_;
    Score               wordEndScoreThresholdFactor_;  // Configured factor, relative to the final within-word threshold
    Score               wordEndScoreThreshold_;        // Absolute threshold derived from the factor in `setModelCombination`
    Histogram           scoreHistogram_;
    Histogram           activeScoreHistogram_;
    Histogram           terminatedScoreHistogram_;
    bool                histogramPruningEnabled_;
    float               lengthNormScale_;
    float               maxLabelsPerTimestep_;
    size_t              maxLabelsLowerBound_;
    size_t              maxLabelsUpperBound_;
    Bliss::Lemma const* blankLemma_;
    Bliss::Lemma const* silenceLemma_;
    Bliss::Lemma const* sentenceEndLemma_;
    Nn::LabelIndex      sentenceEndLabelIndex_;
    size_t              cacheCleanupInterval_;

    bool                sentenceEndFallback_;
    Core::Choice::Value pruningStrategyType_;
    bool                recombinationEnabled_;
    // Timing and beam statistics, per segment and per search step. Both are disabled unless a
    // target is configured.
    mutable Core::XmlChannel statisticsChannel_;
    Core::XmlChannel         stepwiseStatisticsChannel_;
    bool                     stepStatisticsOpen_ = false;

    std::vector<Core::Ref<Nn::LabelScorer>>        labelScorers_;
    Bliss::LexiconRef                              lexicon_;
    robin_hood::unordered_set<const Bliss::Lemma*> nonWordLemmas_;
    Core::Ref<PersistentStateTree>                 network_;
    Core::Ref<const Am::AcousticModel>             acousticModel_;
    Core::Ref<Lm::ScaledLanguageModel>             languageModel_;
    Core::Channel                                  debugChannel_;

    // Pre-allocated intermediate vectors
    std::vector<int>                          hypIndexToContextIndexMap_;
    std::vector<WithinWordExtensionCandidate> withinWordExtensions_;
    std::vector<WordEndExtensionCandidate>    wordEndExtensions_;
    std::vector<LabelHypothesis>              beam_;
    mutable CommonPrefixCache                 commonPrefixCache_;
    std::vector<LabelHypothesis>              newBeam_;
    std::vector<LabelHypothesis>              wordEndHypotheses_;
    std::vector<Nn::ScoringContextRef>        scoringContexts_;
    std::vector<LabelHypothesis>              tempHypotheses_;

    // Score accessors of the word-end hypothesis currently being expanded, indexed by label scorer
    std::vector<Nn::ScoreAccessorRef> wordEndScoreAccessors_;

    // Precomputed successor/exit lookups (offset tables + contiguous data).
    std::vector<size_t>                    stateSuccessorsOffset_;
    std::vector<StateId>                   stateSuccessors_;
    std::vector<size_t>                    stateExitsOffset_;
    std::vector<PersistentStateTree::Exit> stateExits_;

    size_t currentSearchStep_;
    size_t totalTimesteps_;
    bool   finishedSegment_;
    bool   searchStepsOpen_;  // Whether the `search-steps` element of the current segment is open

    Core::StopWatch initializationTime_;
    Core::StopWatch featureProcessingTime_;
    Core::StopWatch finalizeScoringTime_;  // Scoring time during finalizeHypotheses
    Core::StopWatch recognitionTime_;
    /*
     * Phases of `scoreAndPruneExtensions` per label scorer, adding up to the matching
     * `scoreAndPruneExtensionsTimes_` entry. Scorers that compute scores lazily do that work
     * during the score readout; the pruning phase also prepares the next scorer's contexts.
     */
    std::vector<Core::StopWatch> scoreAndPruneExtensionsTimes_;
    std::vector<Core::StopWatch> scoringTimes_;
    std::vector<Core::StopWatch> scoreReadoutTimes_;
    std::vector<Core::StopWatch> intermediatePruningTimes_;
    Core::StopWatch              buildWithinWordHypsTime_;
    Core::StopWatch              recombinationTime_;
    Core::StopWatch              beamPruningTime_;
    /*
     * Phases of `expandAndPruneWordEndHypotheses`, adding up to `wordEndExpansionTime_`, each with
     * the language model calls it makes reported inside it.
     */
    Core::StopWatch wordEndExpansionTime_;
    Core::StopWatch wordEndExtensionTime_;
    Core::StopWatch wordEndScorePruningTime_;
    Core::StopWatch wordEndHypBuildingTime_;
    /*
     * Language model time, reported inside the phase that made the calls: `lm-time` for scoring and
     * `lm-history-extension-time` for extending a history. Extending a history is a node lookup for
     * an n-gram model, but copies and hashes the token sequence for a recurrent one, so it is timed
     * rather than left unaccounted for in its phase.
     */
    Core::StopWatch wordEndExtensionLmTime_;
    Core::StopWatch lmHistoryExtensionTime_;
    Core::StopWatch finalizeLmTime_;
    Core::StopWatch finalizeTime_;

    Core::Statistics<u32>              numInputHyps_;
    Core::Statistics<u32>              numWithinWordExtensionsAfterPrePruning_;
    std::vector<Core::Statistics<u32>> numWithinWordHypsAfterIntermediatePruning_;
    Core::Statistics<u32>              numTerminatedHypsAfterScorePruning_;
    Core::Statistics<u32>              numTerminatedHypsAfterRecombination_;
    Core::Statistics<u32>              numTerminatedHypsAfterBeamPruning_;
    Core::Statistics<u32>              numActiveHypsAfterScorePruning_;
    Core::Statistics<u32>              numActiveHypsAfterRecombination_;
    Core::Statistics<u32>              numActiveHypsAfterBeamPruning_;
    Core::Statistics<u32>              numWordEndExtensionsBeforePruning_;
    Core::Statistics<u32>              numActiveWordEndHypsAfterPruning_;
    Core::Statistics<u32>              numActiveWordEndHypsAfterScorePruning_;
    Core::Statistics<u32>              numActiveWordEndHypsAfterRecombination_;
    Core::Statistics<u32>              numActiveWordEndHypsAfterBeamPruning_;
    Core::Statistics<u32>              numActiveTrees_;

    template<typename Element>
    bool matchesHypothesisFilter(Element const& element, HypothesisFilter filter) const;

    template<typename Element>
    Element const* getBestHypothesis(std::vector<Element> const& elements, HypothesisFilter filter) const;

    LabelHypothesis const* getWorstHypothesis(std::vector<LabelHypothesis> const& hypotheses, HypothesisFilter filter) const;

    // Overall best while preferring terminated over active hypotheses if any terminated ones exist
    LabelHypothesis const& getOutputHypothesis(std::vector<LabelHypothesis> const& hypotheses) const;

    void logStatistics() const;

    /*
     * Log the timing and statistics of the search itself, without the label scorers.
     */
    void logOwnStatistics() const;

    /*
     * Run the multi-scorer loop: create within-word extensions from the first scorer, update scores
     * with subsequent scorers, apply intermediate pruning after each scorer.
     * Populates `withinWordExtensions_`. Returns false if no extensions survive (decode step should abort).
     */
    Core::Expected<bool> scoreAndPruneExtensions();

    /*
     * Read the scores and timeframes of the current label scorer into `scoreSpans` and
     * `scoreTimes`. Lazily computing scorers do their work here.
     */
    void readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const;

    /*
     * Create the within-word extension candidates from the scores of the first label scorer,
     * pre-pruning by score while they are created.
     */
    void createWithinWordExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes);

    /*
     * Add the scores of label scorer `scorerIdx` to the existing within-word extension candidates.
     */
    void updateWithinWordExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes);

    /*
     * Collect the scoring contexts for the next label scorer into `scoringContexts_`, dropping the
     * hypotheses whose extensions did not survive pruning.
     */
    void prepareNextScoringContexts(size_t scorerIdx);

    /*
     * Create new beam hypotheses from the surviving within-word extensions.
     * Carries over terminated hypotheses from the current beam and adds new ones from extensions.
     * Populates `newBeam_`.
     */
    Core::Status buildNewBeamFromExtensions();

    /*
     * Expand within-word hypotheses in `newBeam_` to word-end hypotheses by applying
     * the language model. Prune word-end hypotheses, create word-end label hypotheses,
     * and merge them back into `newBeam_`.
     */
    Core::Status expandAndPruneWordEndHypotheses();

    /*
     * Create one word-end extension candidate per exit of every hypothesis in `newBeam_`,
     * applying the language model and the word-end transition scores.
     * Populates `wordEndExtensions_`.
     */
    Core::Status createWordEndExtensions();

    /*
     * Prune `wordEndExtensions_` according to the configured pruning strategy.
     */
    void pruneWordEndExtensions();

    /*
     * Create word-end hypotheses from the surviving extensions, updating the LM history, and merge
     * them into `newBeam_`. Populates `wordEndHypotheses_`.
     */
    void buildWordEndHypotheses();

    /*
     * Open the per-step statistics element before the first statistic of a step is written, and
     * close it again when the step ends. A step that can't be scored yet writes nothing, so it
     * neither opens an element nor consumes a step number.
     */
    void openStepStatistics();
    void closeStepStatistics();

    /*
     * The `search-steps` element wraps the step statistics of one segment in the stepwise statistics channel.
     * `closeSearchSteps` does nothing if the element isn't open.
     */
    void openSearchSteps();
    void closeSearchSteps();

    // A segment with a failed step can't be continued, so close its `search-steps` element. Returns `status`.
    Core::Status closeSearchStepsOnError(Core::Status status);

    /*
     * Log the per-step statistics and debug output for the current beam.
     */
    void logStepStatistics();

    /*
     * Apply the final score-pruning stage to `newBeam_` according to the configured pruning strategy.
     * In `joint` mode active and terminated hypotheses are pruned against the overall best hypothesis;
     * in `separate` mode terminated ones are pruned against the best terminated hypothesis.
     */
    void pruneNewBeamByScore();

    /*
     * Apply the final max-beam-size pruning stage to `newBeam_` according to the configured pruning
     * strategy. In `separate` mode active and terminated hypotheses each get their own beam size.
     */
    void pruneNewBeamBySize();

    /*
     * Helper function for joint pruning of extensions/hypotheses by a relative score threshold
     * and by max beam size. Calculates an absolute threshold based on the reference score
     * (`referenceScore` if given, otherwise the best score in `hypotheses`) + relative threshold
     * and a score histogram, then removes everything below it. Works generically on
     * WithinWordExtensionCandidate, WordEndExtensionCandidate and LabelHypothesis via their
     * `pruningScore()` accessor.
     */
    template<typename Element>
    void scorePruning(std::vector<Element>& hypotheses, PruningParams const& pruningParams);

    /*
     * Score pruning applied separately for active/terminated extensions/hypotheses.
     * Works generically on WordEndExtensionCandidate and LabelHypothesis via their
     * `pruningScore()` accessor and their `isActive` flag.
     */
    template<typename Element>
    void separateScorePruning(
            std::vector<Element>& hypotheses,
            PruningParams const&  activePruningParams,
            PruningParams const&  terminatedPruningParams);

    /*
     * Helper function for recombination of hypotheses at the same point in the tree with the same
     * scoring context, LM history and activity status (so terminated hypotheses are never
     * recombined with active ones). Hypotheses at a root state (i.e. word-end hypotheses, which
     * always own a freshly created trace) are chained together as trace siblings for lattice
     * building. Hypotheses at any other state are not, since they may still share an unmodified
     * trace object from their last word boundary, which would make sibling-chaining unsafe.
     */
    void recombination(std::vector<LabelHypothesis>& hypotheses);

    /*
     * Count hyps with `isActive` flag in `newBeam_`
     */
    size_t numActiveHyps() const;

    /*
     * Count hyps in root state with `isActive` flag in `newBeam_`
     */
    size_t numActiveWordEndHyps() const;

    /*
     * Precompute successor and exit lookups for each state to avoid traversing the network structure during decoding.
     * Successors and exits are stored in the contiguous vectors stateSuccessors_ and stateExits_.
     * for a state `s`, the corresponding ranges are indexed by
     * (stateSuccessorsOffset_[s], stateSuccessorsOffset_[s+1]) and (stateExitsOffset_[s], stateExitsOffset_[s+1])
     */
    void createSuccessorLookups();

    /*
     * After reaching the segment end, only keep terminated hypotheses.
     * If there are none, fall back to active hypotheses at a word end (i.e. in a root state)
     * and if there are none of those either, fall back to all remaining hypotheses or
     * construct an empty hypothesis if `sentence-end-fall-back` is false.
     * The fallback hypotheses are terminated like a normal sentence-end prediction,
     * they get the sentence-end AM and LM score added as well as a trace item with
     * the sentence-end pronunciation.
     */
    Core::Status finalizeHypotheses();
};

}  // namespace Search

#endif  // TREE_LABELSYNC_BEAM_SEARCH_HH
