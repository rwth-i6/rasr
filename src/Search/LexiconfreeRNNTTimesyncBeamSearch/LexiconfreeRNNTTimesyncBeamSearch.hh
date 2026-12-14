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

#ifndef LEXICONFREE_RNNT_TIMESYNC_BEAM_SEARCH_HH
#define LEXICONFREE_RNNT_TIMESYNC_BEAM_SEARCH_HH

#include <optional>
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
 * Time synchronous beam search algorithm without pronunciation lexicon, word-level LM or transition model
 * for an open vocabulary search with standard (non-monotonic) RNN-T/Transducer models.
 * At each timestep, multiple non-blank labels can be predicted.
 * A hypothesis is finished in the current timestep if it has emitted a blank label.
 * Supports global pruning by max beam-size and by score difference to the best hypothesis.
 * Uses one or more LabelScorers for context initialization/extension and scoring.
 * The LabelScorers are applied one after another with intermediate pruning in-between.
 *
 * The search requires a lexicon that represents the vocabulary. Each lemma is viewed as a token with its index
 * in the lexicon corresponding to the associated output index of the label scorer.
 */
class LexiconfreeRNNTTimesyncBeamSearch : public SearchAlgorithmV2 {
public:
    static const Core::ParameterIntVector   paramMaxBeamSizes;
    static const Core::ParameterFloatVector paramScoreThresholds;
    static const Core::ParameterInt         paramNumHistogramBins;
    static const Core::ParameterBool        paramEnableHistogramPruning;
    static const Core::ParameterFloat       paramLengthNormScale;
    static const Core::ParameterInt         paramMaxLabelsPerFrame;
    static const Core::ParameterInt         paramBlankLabelIndex;
    static const Core::ParameterInt         paramSentenceEndLabelIndex;
    static const Core::ParameterBool        paramSentenceEndFallBack;
    static const Core::ParameterInt         paramCacheCleanupInterval;
    static const Core::ParameterInt         paramMaximumStableDelay;
    static const Core::ParameterInt         paramMaximumStableDelayPruningInterval;
    static const Core::Choice               choiceRecombinationMode;
    static const Core::ParameterChoice      paramRecombinationMode;

    LexiconfreeRNNTTimesyncBeamSearch(Core::Configuration const&);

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
        Search::TimeframeIndex           timeframe;       // Timestamp of `nextToken` for traceback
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
        std::vector<Nn::ScoringContextRef> scoringContexts;     // Contexts to compute scores based on this hypothesis, one per label scorer
        Nn::LabelIndex                     currentToken;        // Most recent token in associated label sequence (useful to infer transition type)
        size_t                             length;              // Number of tokens in hypothesis for length normalization
        Score                              score;               // Full score of hypothesis
        Score                              scaledScore;         // Length-normalized score of hypothesis
        std::vector<Nn::LabelIndex>        outputTokens;        // Previously predicted non-blank output tokens of hypothesis
        size_t                             outputTokensHash;    // Hash of `outputTokens`, updated incrementally on extension to avoid rehashing the full vector for recombination
        Core::Ref<LatticeTrace>            trace;               // Associated trace for traceback or lattice building off of hypothesis
        bool                               reachedSentenceEnd;  // Flag whether hypothesis trace contains a sentence end emission

        LabelHypothesis();
        LabelHypothesis(LabelHypothesis const& base, ExtensionCandidate const& extension, std::vector<Nn::ScoringContextRef> const& newScoringContexts, float lengthNormScale);

        bool operator<(LabelHypothesis const& other) const {
            return scaledScore < other.scaledScore;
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
    float                       lengthNormScale_;
    size_t                      maxLabelsPerFrame_;
    Nn::LabelIndex              blankLabelIndex_;
    Bliss::Lemma const*         blankLemma_;
    bool                        useSentenceEnd_;
    Bliss::Lemma const*         sentenceEndLemma_;
    Nn::LabelIndex              sentenceEndLabelIndex_;
    std::vector<Nn::LabelIndex> nonWordLabelIndices_;
    bool                        sentenceEndFallback_;
    size_t                      cacheCleanupInterval_;
    size_t                      maximumStableDelay_;
    size_t                      maximumStableDelayPruningInterval_;
    Core::Choice::Value         recombinationMode_;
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

    std::vector<LabelHypothesis> innerHyps_;  // Hyps that are active at the current timestep, so which can still be extended
    std::vector<LabelHypothesis> outerHyps_;  // Hyps that are finished for this timestep are waiting for the next timestep (ended with blank)

    // Pre-allocated intermediate vectors
    std::vector<int>                   hypIndexToContextIndexMap_;
    std::vector<ExtensionCandidate>    extensions_;
    std::vector<LabelHypothesis>       newBeam_;
    std::vector<Nn::ScoringContextRef> scoringContexts_;
    std::vector<LabelHypothesis>       tempHypotheses_;

    Core::StopWatch initializationTime_;
    Core::StopWatch featureProcessingTime_;
    Core::StopWatch recognitionTime_;
    /*
     * Phases of scoring and pruning the blank and non-blank extensions per label scorer, adding up to
     * the matching `scoreAndPruneExtensionsTimes_` entry. Scorers that compute scores lazily do that
     * work during the score readout.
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
    std::vector<Core::Statistics<u32>> numHypsAfterIntermediatePruning_;  // Non-blank extensions only
    Core::Statistics<u32>              numOuterHyps_;
    Core::Statistics<u32>              numInnerHyps_;
    Core::Statistics<u32>              numInnerAndOuterHyps_;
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
     * Infer type of transition between two tokens based on whether each of them is blank
     * and/or whether they are the same
     */
    Nn::TransitionType inferTransitionType(Nn::LabelIndex prevLabel, Nn::LabelIndex nextLabel) const;

    /*
     * Create the blank extension candidates in `extensions_` for all inner hyps from the scores of the first label scorer
     */
    void createBlankExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors);

    /*
     * Create the non-blank extension candidates in `extensions_` for all inner hyps from the scores of the first label scorer
     */
    void createExtensions(std::vector<std::optional<Nn::ScoreAccessorRef>> const& scoreAccessors);

    /*
     * Score `extensions` (raw score) with labelScorers_[1..], applying intermediate score-threshold
     * and max-beam-size pruning after each of them except the last.
     * `countStatistics` enables the intermediate pruning statistics.
     * Returns false if one of these label scorers can't score any of the needed contexts yet, e.g. because it
     * hasn't received enough input. Then the timestep has to be redone later.
     */
    Core::Expected<bool> scoreAndPruneWithRemainingLabelScorers(std::vector<ExtensionCandidate>& extensions, std::vector<LabelHypothesis> const& baseHyps, bool countStatistics);

    /*
     * Append a new hypothesis to `hyps` for every extension in `extensions_` on top of its base hyp in `innerHyps_`
     */
    Core::Status buildHypsFromExtensions(std::vector<LabelHypothesis>& hyps);

    /*
     * Helper function for pruning to a given score-threshold/max-beam-size, approximated via
     * scoreHistogram_. Compares elements via `scoreFn`, so the caller states explicitly whether that
     * means raw or length-normalized (scaled) score for the given Element type
     */
    template<typename Element, typename ScoreFn>
    void scorePruning(std::vector<Element>& elements, Score relativeThreshold, size_t maxBeamSize, ScoreFn scoreFn);

    /*
     * Helper function for recombination of hypotheses with the same scoring context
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
     * Log the per-step statistics and debug output for the current beam.
     */
    void logStepStatistics();

    /*
     * Prune away all hypotheses that have not reached sentence end.
     * If no hypotheses would survive this, either construct an empty one or keep the beam intact if sentence-end fallback is enabled.
     */
    void finalizeHypotheses();

    /*
     * Apply maximum-stable-delay-pruning to beam_
     */
    void maximumStableDelayPruning();
};

}  // namespace Search

#endif  // LEXICONFREE_RNNT_TIMESYNC_BEAM_SEARCH_HH
