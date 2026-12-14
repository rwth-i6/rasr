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

#ifndef LEXICONFREE_TIMESYNC_BEAM_SEARCH_HH
#define LEXICONFREE_TIMESYNC_BEAM_SEARCH_HH

#include <span>

#include <Bliss/Lexicon.hh>
#include <Core/Channel.hh>
#include <Core/Parameter.hh>
#include <Core/StopWatch.hh>
#include <Nn/LabelScorer/DataView.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/Histogram.hh>
#include <Search/SearchV2.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>

namespace Search {

/*
 * Simple time synchronous beam search algorithm without pronunciation lexicon, word-level LM or transition model.
 * Can handle a blank symbol if a blank index is set.
 * Main purpose is open vocabulary search with CTC/Neural Transducer (or similar) models.
 * Supports global pruning by max beam-size and by score difference to the best hypothesis.
 * Uses one or more LabelScorers for context initialization/extension and scoring.
 * The LabelScorers are applied one after another with intermediate pruning in-between.
 *
 * The search requires a lexicon that represents the vocabulary. Each lemma is viewed as a token with its index
 * in the lexicon corresponding to the associated output index of the label scorer.
 */
class LexiconfreeTimesyncBeamSearch : public SearchAlgorithmV2 {
public:
    static const Core::ParameterIntVector   paramMaxBeamSizes;
    static const Core::ParameterFloatVector paramScoreThresholds;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterBool        paramEnableHistogramPruning;
    static const Core::ParameterInt         paramBlankLabelIndex;
    static const Core::ParameterInt         paramSilenceLabelIndex;
    static const Core::ParameterInt         paramSentenceEndLabelIndex;
    static const Core::ParameterBool        paramCollapseRepeatedLabels;
    static const Core::ParameterInt         paramMaxExtensionsPerHyp;
    static const Core::ParameterInt         paramCacheCleanupInterval;
    static const Core::ParameterInt         paramMaximumStableDelay;
    static const Core::ParameterInt         paramMaximumStableDelayPruningInterval;
    static const Core::Choice               choiceRecombinationMode;
    static const Core::ParameterChoice      paramRecombinationMode;

    LexiconfreeTimesyncBeamSearch(Core::Configuration const&);

    // Inherited methods from `SearchAlgorithmV2`

    Speech::ModelCombination::Mode requiredModelCombination() const override;
    bool                           setModelCombination(Speech::ModelCombination const& modelCombination) override;
    Core::Status                   enterSegment(Bliss::SpeechSegment const* = nullptr) override;
    Core::Status                   finishSegment() override;
    Core::Status                   putFeature(Nn::DataView const& feature) override;
    Core::Status                   putFeatures(Nn::DataView const& features, size_t nTimesteps) override;

    Core::Ref<const Traceback>      getCurrentBestTraceback() const override;
    Core::Ref<const LatticeAdaptor> getCurrentBestWordLattice() const override;
    Core::Ref<const LatticeTrace>   getCurrentBestLatticeTrace() const override;
    Core::Ref<const LatticeTrace>   getCommonPrefix() const override;
    void                            cutTracesBefore(Core::Ref<const LatticeTrace> const& trace) override;

    Core::Expected<bool> decodeStep() override;

protected:
    /*
     * Possible extension for some label hypothesis in the beam
     */
    struct ExtensionCandidate {
        Nn::LabelIndex                   nextToken;       // Proposed token to extend the hypothesis with
        const Bliss::LemmaPronunciation* pron;            // Pronunciation of lemma corresponding to `nextToken` for traceback
        Score                            score;           // Would-be score of full hypothesis after extension
        Search::TimeframeIndex           timeframe;       // Latest frame at which a label scorer scored `nextToken`, 0 if none did
        Nn::TransitionType               transitionType;  // Type of transition toward `nextToken`
        size_t                           baseHypIndex;    // Index of base hypothesis in global beam

        bool operator<(ExtensionCandidate const& other) const {
            return score < other.score;
        }
    };

    /*
     * Struct containing all information about a single hypothesis in the beam
     */
    struct LabelHypothesis {
        std::vector<Nn::ScoringContextRef> scoringContexts;  // Context to compute scores based on this hypothesis
        Nn::LabelIndex                     currentToken;     // Most recent token in associated label sequence (useful to infer transition type)
        Score                              score;            // Full score of hypothesis
        Core::Ref<LatticeTrace>            trace;            // Associated trace for traceback or lattice building off of hypothesis

        LabelHypothesis();
        LabelHypothesis(LabelHypothesis const& base, ExtensionCandidate const& extension, std::vector<Nn::ScoringContextRef> const& newScoringContexts);

        bool operator<(LabelHypothesis const& other) const {
            return score < other.score;
        }

        /*
         * Get string representation for debugging.
         */
        std::string toString() const;
    };

private:
    std::vector<size_t>         maxBeamSizes_;
    std::vector<bool>           useScorePruning_;
    std::vector<Score>          scoreThresholds_;
    Histogram                   scoreHistogram_;
    bool                        histogramPruningEnabled_;
    bool                        useBlank_;
    Nn::LabelIndex              blankLabelIndex_;
    bool                        useSilence_;
    Nn::LabelIndex              silenceLabelIndex_;
    std::vector<Nn::LabelIndex> nonWordLabelIndices_;
    bool                        useSentenceEnd_;
    Bliss::Lemma const*         sentenceEndLemma_;
    Nn::LabelIndex              sentenceEndLabelIndex_;
    bool                        collapseRepeatedLabels_;
    size_t                      cacheCleanupInterval_;
    size_t                      maximumStableDelay_;
    size_t                      maximumStableDelayPruningInterval_;
    bool                        recombinationEnabled_;
    size_t                      maxExtensionsPerHyp_;
    // Timing and beam statistics, per segment and per search step. Both are disabled unless a
    // target is configured.
    mutable Core::XmlChannel statisticsChannel_;
    Core::XmlChannel         stepwiseStatisticsChannel_;
    bool                     stepStatisticsOpen_ = false;

    Core::Channel debugChannel_;

    std::vector<Core::Ref<Nn::LabelScorer>> labelScorers_;
    Bliss::LexiconRef                       lexicon_;
    std::vector<LabelHypothesis>            beam_;
    mutable CommonPrefixCache               commonPrefixCache_;

    // Pre-allocated intermediate vectors
    std::vector<int>                   hypIndexToContextIndexMap_;
    std::vector<ExtensionCandidate>    extensions_;
    std::vector<LabelHypothesis>       newBeam_;
    std::vector<Nn::ScoringContextRef> scoringContexts_;
    std::vector<LabelHypothesis>       tempHypotheses_;

    // Indices of all tokens and work buffers of `forEachCandidate`
    std::vector<Nn::LabelIndex>                   allTokens_;
    std::vector<std::pair<Score, Nn::LabelIndex>> tokenSelectionHeap_;
    std::vector<Nn::LabelIndex>                   selectedTokens_;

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
    Core::StopWatch              buildNewBeamTime_;
    Core::StopWatch              recombinationTime_;
    Core::StopWatch              beamPruningTime_;
    Core::StopWatch              finalizeTime_;

    Core::Statistics<u32>              numInputHyps_;
    Core::Statistics<u32>              numExtensionsAfterPrePruning_;
    std::vector<Core::Statistics<u32>> numHypsAfterIntermediatePruning_;
    Core::Statistics<u32>              numHypsAfterRecombination_;
    Core::Statistics<u32>              numHypsAfterPruning_;
    Core::Statistics<u32>              numActiveHyps_;

    size_t currentSearchStep_;
    bool   finishedSegment_;
    bool   searchStepsOpen_;  // Whether the `search-steps` element of the current segment is open

    LabelHypothesis const& getBestHypothesis() const;
    LabelHypothesis const& getWorstHypothesis() const;

    void logStatistics() const;

    /*
     * Log the timing and statistics of the search itself, without the label scorers.
     */
    void logOwnStatistics() const;

    /*
     * Infer type of transition between two tokens based on whether each of them is blank, silence or a nonword
     * and/or whether they are the same
     */
    Nn::TransitionType inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const;

    /*
     * Helper function for acoustic pruning. Calculates an absolute threshold based on best score + relative threshold and
     * score histogram. Removes all hypotheses with a score > absolute threshold.
     */
    template<typename Element>
    void scorePruning(std::vector<Element>& hypotheses, Score relativeThreshold, size_t maxBeamSize);

    /*
     * Helper function for recombination of hypotheses with the same scoring context
     */
    void recombination(std::vector<LabelHypothesis>& hypotheses);

    /*
     * Run the multi-scorer loop: create extensions from the first scorer, update scores with
     * subsequent scorers, apply intermediate pruning after each scorer.
     * Populates `extensions_`. Returns false if no extensions survive (decode step should abort).
     */
    Core::Expected<bool> scoreAndPruneExtensions();

    /*
     * Read the scores and timeframes of the current label scorer into `scoreSpans` and
     * `scoreTimes`. Lazily computing scorers do their work here.
     */
    void readOutScoreAccessors(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>>& scoreSpans, std::vector<Nn::TimeframeIndex>& scoreTimes) const;

    /*
     * Create the extension candidates in `extensions_` from the scores of the first label scorer,
     * pre-pruning by score while they are created.
     */
    void createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes);

    /*
     * Call `visit(tokenIdx, score)` for each token to extend a hypothesis with: the labels the view of the first label
     * scorer covers, limited to the `maxExtensionsPerHyp_` best plus those whose transition isn't scored, and the
     * blank, silence and loop tokens if the view doesn't cover them. `score` is the view's score if it is passed
     * along, otherwise none. Without a view, all tokens are candidates.
     */
    template<typename Visitor>
    void forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, Nn::LabelIndex currentToken, Visitor&& visit);

    /*
     * Add the scores of label scorer `scorerIdx` to the existing extension candidates.
     */
    void updateExtensionScores(size_t scorerIdx, std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors, std::vector<std::optional<Nn::ScoreSpan>> const& scoreSpans, std::vector<Nn::TimeframeIndex> const& scoreTimes);

    /*
     * Collect the scoring contexts for the next label scorer into `scoringContexts_`, dropping the
     * hypotheses whose extensions did not survive pruning.
     */
    void prepareNextScoringContexts(size_t scorerIdx);

    /*
     * Create new beam hypotheses from the surviving extensions in `extensions_`.
     * Populates `newBeam_`.
     */
    Core::Status buildNewBeamFromExtensions();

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
     * Score sentence-end with all label scores for all hypotheses in the beam
     */
    Core::Status finalizeHypotheses();

    /*
     * Apply maximum-stable-delay-pruning to beam_
     */
    void maximumStableDelayPruning();
};

}  // namespace Search

#endif  // LEXICONFREE_TIMESYNC_BEAM_SEARCH_HH
