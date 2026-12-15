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

#ifndef BATCHED_LEXICONFREE_LABELSYNC_BEAM_SEARCH_HH
#define BATCHED_LEXICONFREE_LABELSYNC_BEAM_SEARCH_HH

#include <optional>

#include <Bliss/Lexicon.hh>
#include <Core/Channel.hh>
#include <Core/Parameter.hh>
#include <Core/StopWatch.hh>
#include <Nn/LabelScorer/DataView.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/ScoringContext.hh>
#include <Search/BatchedSearchBase.hh>
#include <Search/Histogram.hh>
#include <Search/SearchV3.hh>
#include <Search/Traceback.hh>

namespace Search {

/*
 * Multi-segment version of `LexiconfreeLabelsyncBeamSearch` (see `SearchAlgorithmV3`).
 *
 * Decodes several segments in lockstep: each search step extends the hypotheses of all unfinished segments by one label.
 * The scoring contexts of all segments are passed to the label scorers in one `getScoreAccessors` call per step (and
 * label scorer) so that the label scorers can batch the computations of all segments.
 * Pruning, recombination, length limits and termination are applied per segment exactly as in
 * `LexiconfreeLabelsyncBeamSearch` and the search uses the same parameters, so for each segment the result is the same
 * as with the single-segment search.
 *
 * Differences to `LexiconfreeLabelsyncBeamSearch`:
 *  - `signalNoMoreFeatures` replaces `finishSegment`; the segment is decoded by the following `decodeStep` calls.
 *  - The output length limit (max-labels-per-timestep with lower and upper bound) only terminates a segment once all of
 *    its features have been passed (or the upper bound is reached); before that, the segment just waits for more
 *    features.
 *  - Label scorer caches are cleaned up based on the global step count instead of the step count of a segment.
 *  - Search statistics are logged per segment when its search is finished; timing statistics and the statistics of the
 *    label scorers are logged for all segments together whenever no unfinished segments are left. Timers of the work
 *    that runs in the search threads are summed over the threads.
 */
class BatchedLexiconfreeLabelsyncBeamSearch : public BatchedSearchBase {
public:
    static const Core::ParameterIntVector   paramMaxBeamSizes;
    static const Core::ParameterFloatVector paramScoreThresholds;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterBool        paramEnableHistogramPruning;
    static const Core::ParameterInt         paramSentenceEndLabelIndex;
    static const Core::ParameterInt         paramMaxExtensionsPerHyp;
    static const Core::ParameterInt         paramCacheCleanupInterval;
    static const Core::ParameterFloat       paramLengthNormScale;
    static const Core::ParameterFloat       paramMaxLabelsPerTimestep;
    static const Core::ParameterInt         paramMaxLabelsLowerBound;
    static const Core::ParameterInt         paramMaxLabelsUpperBound;
    static const Core::Choice               choicePruningStrategyType;
    static const Core::ParameterChoice      paramPruningStrategyType;
    static const Core::Choice               choiceRecombinationMode;
    static const Core::ParameterChoice      paramRecombinationMode;

    BatchedLexiconfreeLabelsyncBeamSearch(Core::Configuration const&);

    // Inherited methods from `SearchAlgorithmV3`

    Speech::ModelCombination::Mode  requiredModelCombination() const override;
    bool                            setModelCombination(Speech::ModelCombination const& modelCombination) override;
    Core::Ref<const Traceback>      getCurrentBestTraceback(SegmentHandle segment) const override;
    Core::Ref<const LatticeAdaptor> getCurrentBestWordLattice(SegmentHandle segment) const override;
    Core::Ref<const LatticeTrace>   getCurrentBestLatticeTrace(SegmentHandle segment) const override;
    Core::Ref<const LatticeTrace>   getCommonPrefix(SegmentHandle segment) const override;

protected:
    /*
     * Possible extension for some label hypothesis in the beam
     */
    struct ExtensionCandidate {
        Nn::LabelIndex                   nextToken;       // Proposed token to extend the hypothesis with
        const Bliss::LemmaPronunciation* pron;            // Pronunciation of lemma corresponding to `nextToken` for traceback
        Score                            score;           // Would-be score of full hypothesis after extension
        Search::TimeframeIndex           timeframe;       // Timestamp of `nextToken` for traceback
        Nn::TransitionType               transitionType;  // Type of transition toward `nextToken`
        size_t                           baseHypIndex;    // Index of base hypothesis in the beam of the segment
        bool                             isActive;        // Indicates whether the extension has not produced a sentence-end label yet

        inline Score pruningScore() const {
            return score;
        }

        bool operator<(ExtensionCandidate const& other) const {
            return score < other.score;
        }
    };

    /*
     * Struct containing all information about a single hypothesis in the beam
     */
    struct LabelHypothesis {
        std::vector<Nn::ScoringContextRef> scoringContexts;  // Contexts to compute scores based on this hypothesis
        Nn::LabelIndex                     currentToken;     // Most recent token in associated label sequence (useful to infer transition type)
        size_t                             length;           // Number of tokens in hypothesis for length normalization
        Score                              score;            // Full score of hypothesis
        Score                              scaledScore;      // Length-normalized score of hypothesis
        Core::Ref<LatticeTrace>            trace;            // Associated trace for traceback or lattice building off of hypothesis
        bool                               isActive;         // Indicates whether the hypothesis has not produced a sentence-end label yet

        LabelHypothesis();
        LabelHypothesis(LabelHypothesis const& base, ExtensionCandidate const& extension, std::vector<Nn::ScoringContextRef> const& newScoringContexts, float lengthNormScale);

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
         * Get string representation for debugging.
         */
        std::string toString() const;
    };

    /*
     * All search data of a single segment
     */
    struct SegmentState : public SegmentStateBase {
        std::vector<LabelHypothesis> beam;
        size_t                       currentSearchStep;

        // Intermediate data of the current search step
        std::vector<int>                hypIndexToContextIndexMap;  // Maps beam index to position of its context in the global context list of the step
        std::vector<ExtensionCandidate> extensions;
        bool                            stepFailed;  // No extensions could be created in the current step

        Core::Statistics<u32>              numInputHyps;
        Core::Statistics<u32>              numExtensionsBeforeFirstPruning;
        std::vector<Core::Statistics<u32>> numHypsAfterIntermediatePruning;
        Core::Statistics<u32>              numTerminatedHypsAfterScorePruning;
        Core::Statistics<u32>              numTerminatedHypsAfterRecombination;
        Core::Statistics<u32>              numTerminatedHypsAfterBeamPruning;
        Core::Statistics<u32>              numActiveHypsAfterScorePruning;
        Core::Statistics<u32>              numActiveHypsAfterRecombination;
        Core::Statistics<u32>              numActiveHypsAfterBeamPruning;

        SegmentState(SegmentHandle handle, std::string const& name, size_t numLabelScorers);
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

    /*
     * Intermediate buffers and timers of one search thread (see `BatchedSearchBase::parallelForSegments`)
     */
    struct ThreadBuffers {
        std::vector<ExtensionCandidate>               extensions;      // Extensions of the first label scorer before pruning
        std::vector<LabelHypothesis>                  newBeam;         // New beam before pruning
        std::vector<LabelHypothesis>                  tempHypotheses;  // Used by recombination
        std::vector<Nn::LabelIndex>                   selectedTokens;  // Tokens selected by `forEachCandidate`
        std::vector<std::pair<Score, Nn::LabelIndex>> tokenHeap;       // Used by `forEachCandidate`
        Histogram                                     scoreHistogram;
        Histogram                                     activeScoreHistogram;
        Histogram                                     terminatedScoreHistogram;

        // Phases of the search step done by this thread (see `logSearchStepBreakdown`)
        std::vector<Core::StopWatch> scoreReadoutTimes;         // Per label scorer
        std::vector<Core::StopWatch> intermediatePruningTimes;  // Per label scorer
        Core::StopWatch              buildNewBeamTime;
        Core::StopWatch              recombinationTime;
        Core::StopWatch              beamPruningTime;

        ThreadBuffers(size_t numHistogramBins);
    };

    std::vector<size_t> maxBeamSizes_;
    std::vector<bool>   useScorePruning_;
    std::vector<Score>  scoreThresholds_;
    bool                histogramPruningEnabled_;
    float               lengthNormScale_;
    float               maxLabelsPerTimestep_;
    size_t              maxLabelsLowerBound_;
    size_t              maxLabelsUpperBound_;
    Nn::LabelIndex      sentenceEndLabelIndex_;
    Core::Choice::Value pruningStrategyType_;
    bool                recombinationEnabled_;
    size_t              maxExtensionsPerHyp_;
    size_t              cacheCleanupInterval_;

    Core::Channel debugChannel_;

    Bliss::LexiconRef lexicon_;

    // Pre-allocated intermediate vectors
    std::vector<SegmentState*>         stepSegments_;
    std::vector<Nn::ScoringContextRef> scoringContexts_;
    std::vector<ThreadBuffers>         threadBuffers_;  // One per search thread

    /*
     * Phases of the search step per label scorer in the main thread (wall-clock time): scoring and pruning the extensions
     * in total, the label scorer call (or waiting for it) and the parts of score readout and intermediate pruning that
     * are done in the main thread. The rest of score readout and pruning is timed per search thread.
     */
    std::vector<Core::StopWatch> scoreAndPruneExtensionsTimes_;
    std::vector<Core::StopWatch> scoringTimes_;
    std::vector<Core::StopWatch> scoreReadoutTimes_;
    std::vector<Core::StopWatch> intermediatePruningTimes_;

    // Inherited methods from `BatchedSearchBase`
    Core::Expected<std::unique_ptr<SegmentStateBase>> createSegmentState(SegmentHandle handle, std::string const& name) override;
    Core::Expected<bool>                              decodeGroupStep(size_t group) override;
    void                              logSegmentStatistics(SegmentStateBase const& segment) const override;
    void                              releaseSegmentState(SegmentStateBase& segment) override;
    void                              logSearchStepBreakdown() const override;
    void                              resetSearchStepBreakdown() override;

    // Maximum number of output labels of the segment given its number of features so far
    size_t maxOutputLength(SegmentState const& segment) const;

    // Whether the segment can take part in a search step (unfinished, below the length limit, active hypotheses)
    bool canMakeStep(SegmentState const& segment) const;

    // Prepare the next step of the segments and collect the contexts of the first label scorer
    void collectScoringContexts(std::vector<SegmentState*> const& segments, std::vector<Nn::ScoringContextRef>& contexts);

    // Pipelining: start the label scorer call for the next step of the group in the background
    void startNextScoring(size_t group);

    template<typename Element>
    bool matchesHypothesisFilter(Element const& element, HypothesisFilter filter) const;

    template<typename Element>
    Element const* getBestHypothesis(std::vector<Element> const& elements, HypothesisFilter filter) const;

    LabelHypothesis const* getWorstHypothesis(std::vector<LabelHypothesis> const& hypotheses, HypothesisFilter filter) const;

    // Overall best while preferring terminated over active hypotheses if any terminated ones exist
    LabelHypothesis const& getOutputHypothesis(std::vector<LabelHypothesis> const& hypotheses) const;

    /*
     * Call `visit(tokenIdx, score)` for each token to extend a hypothesis with: the labels the view of the first label
     * scorer covers, limited to the `maxExtensionsPerHyp_` best (plus sentence-end if it can't be ranked or has its own
     * pruning pool), and the sentence end if the view doesn't cover it. `score` is the view's score if it is passed
     * along, otherwise none. Without a view, all tokens are candidates. Uses the token buffers of `buffers`.
     */
    template<typename Visitor>
    void forEachCandidate(std::optional<Nn::ScoreSpan> const& scoreSpan, Nn::LabelIndex currentToken, ThreadBuffers& buffers, Visitor&& visit) const;

    /*
     * Extend the hypotheses of the segment with the scores of the first label scorer (with score-based pre-pruning)
     * or update the scores of its extensions with the scores of a later label scorer.
     */
    void scoreExtensions(SegmentState&                                           segment,
                         std::vector<ExtensionCandidate>&                        extensions,
                         size_t                                                  scorerIdx,
                         std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors,
                         std::vector<std::optional<Nn::ScoreSpan>> const&        scoreSpans,
                         std::vector<Nn::TimeframeIndex> const&                  scoreTimes,
                         ThreadBuffers&                                          buffers);

    // Intermediate pruning of the extensions of the segment after the given label scorer
    void pruneExtensions(SegmentState& segment, std::vector<ExtensionCandidate>& extensions, size_t scorerIdx, ThreadBuffers& buffers);

    // Create the new beam of the segment from its surviving extensions and prune it
    Core::Status createNewBeam(SegmentState& segment, ThreadBuffers& buffers);

    /*
     * Helper function for acoustic pruning of hypotheses. Calculates an absolute threshold based on best score + relative threshold and
     * score histogram. If given, referenceScore is used instead of the best score in hypotheses for relative pruning.
     * Removes all elements worse than the absolute threshold.
     */
    template<typename Element>
    void scorePruning(std::vector<Element>& hypotheses, PruningParams const& pruningParams, Histogram& scoreHistogram);

    /*
     * Score pruning applied separately for active/terminated hypotheses.
     */
    template<typename Element>
    void separateScorePruning(
            std::vector<Element>& elements,
            PruningParams const&  activePruningParams,
            PruningParams const&  terminatedPruningParams,
            ThreadBuffers&        buffers);

    /*
     * Helper function for recombination of hypotheses with the same scoring context
     */
    void recombination(std::vector<LabelHypothesis>& hypotheses, std::vector<LabelHypothesis>& tempHypotheses);

    /*
     * Count hyps with `isActive` flag
     */
    size_t numActiveHyps(std::vector<LabelHypothesis> const& hypotheses) const;
};

}  // namespace Search

#endif  // BATCHED_LEXICONFREE_LABELSYNC_BEAM_SEARCH_HH
