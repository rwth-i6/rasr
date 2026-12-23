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

#ifndef LEXICONFREE_RNNT_ALIGNSYNC_BEAM_SEARCH_HH
#define LEXICONFREE_RNNT_ALIGNSYNC_BEAM_SEARCH_HH

#include <optional>
#include <string>
#include <utility>
#include <vector>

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
 * Alignment synchronous beam search algorithm without pronunciation lexicon, word-level LM or transition model
 * for an open vocabulary search with standard (non-monotonic) RNN-T/Transducer models.
 * Each search step extends every active hypothesis by one token, either blank or a label. Only blank moves a hypothesis
 * to the next frame, so the hypotheses of a step have the same alignment length but are at different frames.
 * A hypothesis terminates when the label scorers have no more frame for it. Hypotheses with more labels terminate later,
 * so terminated hypotheses are kept and pruned separately from the active ones.
 * Supports pruning by max beam-size and by score difference to the best hypothesis.
 * Uses one or more LabelScorers for context initialization/extension and scoring.
 * The LabelScorers are applied one after another with intermediate pruning in-between.
 *
 * The search requires a lexicon that represents the vocabulary. Each lemma is viewed as a token with its index
 * in the lexicon corresponding to the associated output index of the label scorer.
 */
class LexiconfreeRNNTAlignsyncBeamSearch : public SearchAlgorithmV2 {
public:
    static const Core::ParameterIntVector   paramMaxBeamSizes;
    static const Core::ParameterFloatVector paramScoreThresholds;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterBool        paramEnableHistogramPruning;
    static const Core::ParameterFloat       paramLengthNormScale;
    static const Core::ParameterInt         paramMaxLabelsPerFrame;
    static const Core::ParameterInt         paramMaxExtensionsPerHyp;
    static const Core::ParameterInt         paramBlankLabelIndex;
    static const Core::ParameterInt         paramSentenceEndLabelIndex;
    static const Core::ParameterBool        paramSentenceEndFallBack;
    static const Core::ParameterInt         paramCacheCleanupInterval;
    static const Core::ParameterInt         paramMaximumStableDelay;
    static const Core::ParameterInt         paramMaximumStableDelayPruningInterval;
    static const Core::Choice               choiceRecombinationMode;
    static const Core::ParameterChoice      paramRecombinationMode;

    LexiconfreeRNNTAlignsyncBeamSearch(Core::Configuration const&);

    // Inherited methods from `SearchAlgorithmV2`

    Speech::ModelCombination::Mode requiredModelCombination() const override;

    // If the model combination doesn't fit to the configuration, this returns false and `enterSegment` returns an error
    bool setModelCombination(Speech::ModelCombination const& modelCombination) override;

    Core::Status enterSegment(Bliss::SpeechSegment const* = nullptr) override;
    Core::Status finishSegment() override;
    Core::Status putFeature(Nn::DataView const& feature) override;
    Core::Status putFeatures(Nn::DataView const& features, size_t nTimesteps) override;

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
        size_t                           baseHypIndex;    // Index of base hypothesis in `beam_`

        Score pruningScore() const {
            return score;
        }
    };

    /*
     * Struct containing all information about a single hypothesis in the beam
     */
    struct LabelHypothesis {
        std::vector<Nn::ScoringContextRef> scoringContexts;      // Contexts to compute scores based on this hypothesis, one per label scorer
        Nn::LabelIndex                     currentToken;         // Most recent token in associated label sequence (useful to infer transition type)
        size_t                             numLabelsSinceBlank;  // Number of labels emitted in the current frame, i.e. since the last blank
        size_t                             length;               // Number of labels in hypothesis plus one for length normalization
        Score                              score;                // Full score of hypothesis
        Score                              scaledScore;          // Length-normalized score of hypothesis
        std::vector<Nn::LabelIndex>        outputTokens;         // Labels of the hypothesis without blank, only tracked for `RecombinationModeSum`
        size_t                             outputTokensHash;     // Hash of `outputTokens`, updated with each label to avoid rehashing the full vector
        Core::Ref<LatticeTrace>            trace;                // Associated trace for traceback or lattice building off of hypothesis

        LabelHypothesis();
        LabelHypothesis(LabelHypothesis const& base, ExtensionCandidate const& extension, std::vector<Nn::ScoringContextRef> const& newScoringContexts, float lengthNormScale);

        Score pruningScore() const {
            return scaledScore;
        }

        bool operator<(LabelHypothesis const& other) const {
            return scaledScore < other.scaledScore;
        }

        /*
         * Get string representation for debugging.
         */
        std::string toString() const;
    };

private:
    std::vector<size_t> maxBeamSizes_;
    std::vector<Score>  scoreThresholds_;
    Histogram           scoreHistogram_;
    bool                histogramPruningEnabled_;
    float               lengthNormScale_;
    size_t              maxLabelsPerFrame_;
    size_t              maxExtensionsPerHyp_;
    Nn::LabelIndex      blankLabelIndex_;
    Nn::LabelIndex      sentenceEndLabelIndex_;
    bool                useSentenceEnd_;
    bool                sentenceEndFallback_;
    size_t              cacheCleanupInterval_;
    size_t              maximumStableDelay_;
    size_t              maximumStableDelayPruningInterval_;
    Core::Choice::Value recombinationMode_;
    // Timing and beam statistics, per segment and per search step. Both are disabled unless a
    // target is configured.
    mutable Core::XmlChannel statisticsChannel_;
    Core::XmlChannel         stepwiseStatisticsChannel_;

    Core::Channel debugChannel_;

    std::vector<Core::Ref<Nn::LabelScorer>> labelScorers_;
    Bliss::LexiconRef                       lexicon_;
    Core::Status                            modelCombinationStatus_;  // Whether the search can run with the model combination

    // Together, they contain at least one hypothesis at any time
    std::vector<LabelHypothesis> beam_;            // Active hypotheses
    std::vector<LabelHypothesis> terminatedHyps_;  // Hypotheses that have consumed all frames of the segment

    // Hypotheses that have consumed all frames but have an infinite sentence-end score, without this sentence-end.
    // Only used by `applySentenceEndFallback`
    std::vector<LabelHypothesis> impossibleEndHyps_;

    mutable CommonPrefixCache commonPrefixCache_;

    // Pre-allocated intermediate vectors
    std::vector<int>                   hypIndexToContextIndexMap_;
    std::vector<ExtensionCandidate>    extensions_;
    std::vector<bool>                  hypIsUnscorable_;  // Per hypothesis in `beam_`, whether some label scorer has no frame for it in the current step
    std::vector<LabelHypothesis>       newBeam_;
    std::vector<Nn::ScoringContextRef> scoringContexts_;
    std::vector<LabelHypothesis>       tempHypotheses_;

    // Indices of all tokens and work buffers of `forEachCandidate`
    std::vector<Nn::LabelIndex>                   allTokens_;
    std::vector<std::pair<Score, Nn::LabelIndex>> tokenSelectionHeap_;
    std::vector<Nn::LabelIndex>                   selectedTokens_;

    Core::StopWatch initializationTime_;
    Core::StopWatch featureProcessingTime_;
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
    Core::StopWatch              terminationTime_;
    Core::StopWatch              recombinationTime_;
    Core::StopWatch              beamPruningTime_;

    Core::Statistics<u32>              numInputHyps_;
    Core::Statistics<u32>              numExtensionsAfterPrePruning_;
    std::vector<Core::Statistics<u32>> numHypsAfterIntermediatePruning_;
    Core::Statistics<u32>              numTerminatedHypsAfterRecombination_;
    Core::Statistics<u32>              numTerminatedHypsAfterBeamPruning_;
    Core::Statistics<u32>              numActiveHypsAfterRecombination_;
    Core::Statistics<u32>              numActiveHypsAfterBeamPruning_;

    size_t currentSearchStep_;
    bool   expectMoreFeatures_;  // Whether a hypothesis without scores waits for more input instead of being at the segment end
    bool   finishedSegment_;
    bool   searchStepsOpen_;     // Whether the `search-steps` element of the current segment is open
    bool   stepStatisticsOpen_;  // Whether the `search-step-stats` element of the current step is open

    // Check that the label scorers and the lexicon fit to the configured parameters
    Core::Status checkModelCombination() const;

    // Terminated hypotheses if there are any, otherwise the active ones
    std::vector<LabelHypothesis> const& getOutputHypotheses() const;

    LabelHypothesis const& getBestHypothesis() const;

    // Traces of all active and terminated hypotheses
    std::vector<Core::Ref<LatticeTrace>> getAllTraces() const;

    void logStatistics() const;

    /*
     * Log the timing and statistics of the search itself, without the label scorers.
     */
    void logOwnStatistics() const;

    /*
     * Infer type of transition between two tokens based on whether each of them is blank
     */
    Nn::TransitionType inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const;

    /*
     * Run the multi-scorer loop: create extensions from the first scorer, update scores with
     * subsequent scorers, apply intermediate pruning after each scorer.
     * Populates `extensions_` and marks the hypotheses that have reached the segment end in `hypIsUnscorable_`.
     * Returns false if some hypothesis can't be scored before more input arrives. The step has to be redone then.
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
     * Call `visit(tokenIdx, score)` for each token to extend `hyp` with: the labels the view of the first label scorer
     * covers, limited to the `maxExtensionsPerHyp_` best plus those whose transition isn't scored, and always blank. Only
     * blank if `hyp` has reached the maximum number of labels in the current frame. `score` is the view's score if it is
     * passed along, otherwise none. Without a view, all tokens are candidates.
     */
    template<typename Visitor>
    void forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, LabelHypothesis const& hyp, Visitor&& visit);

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
     * Move the hypotheses marked in `hypIsUnscorable_` from `beam_` to `terminatedHyps_`. If a sentence end is used, it
     * is appended to them and scored by all label scorers that can score it. Those with an infinite sentence-end score go
     * to `impossibleEndHyps_` instead.
     */
    Core::Status terminateHypotheses();

    /*
     * If no hypothesis has been terminated by the end of the segment, use the ones with an impossible sentence end, or
     * else the active ones, if the sentence-end fallback is enabled. Otherwise use an empty hypothesis.
     */
    void applySentenceEndFallback();

    /*
     * Helper function for pruning. Calculates an absolute threshold based on the reference score + relative threshold and
     * score histogram. The reference is the best score in `elements` if not given.
     * Removes all elements with a pruning score > absolute threshold or an infinite score.
     */
    template<typename Element>
    void scorePruning(std::vector<Element>& elements, Score relativeThreshold, size_t maxBeamSize, std::optional<Score> referenceScore = std::nullopt);

    /*
     * Apply the final score and beam size pruning to `newBeam_` and `terminatedHyps_`. Active hypotheses are compared to
     * the overall best one, terminated hypotheses to the best terminated one. The beam size applies to each separately.
     */
    void pruneHypotheses();

    /*
     * Helper function for recombination of hypotheses that are guaranteed to develop in the same way: they have the same
     * scoring contexts and the same number of labels since the last blank. The latter determines how many labels may still
     * be emitted in the current frame, and as it is 0 only after a blank, also the types of the next transitions.
     */
    void recombination(std::vector<LabelHypothesis>& hypotheses);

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
     * Log the per-step statistics and debug output for the current hypotheses.
     */
    void logStepStatistics();

    /*
     * Apply maximum-stable-delay-pruning to `beam_` and `terminatedHyps_`
     */
    void maximumStableDelayPruning();
};

}  // namespace Search

#endif  // LEXICONFREE_RNNT_ALIGNSYNC_BEAM_SEARCH_HH
