/** Copyright 2024 RWTH Aachen University. All rights reserved.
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

#ifndef LABEL_SCORER_HH
#define LABEL_SCORER_HH

#include <optional>

#include <Core/Channel.hh>
#include <Core/CollapsedVector.hh>
#include <Core/Component.hh>
#include <Core/Configuration.hh>
#include <Core/Expected.hh>
#include <Core/Parameter.hh>
#include <Core/ReferenceCounting.hh>
#include <Core/StopWatch.hh>
#include <Core/Types.hh>
#include <Core/XmlStream.hh>
#include <Flow/Timestamp.hh>
#include <Flow/Vector.hh>
#include <Mm/FeatureScorer.hh>
#include <Nn/Types.hh>
#include <Search/Types.hh>
#include <Speech/Feature.hh>
#include <Speech/Types.hh>

#include "DataView.hh"
#include "ScoreAccessor.hh"
#include "ScoringContext.hh"
#include "TransitionTypes.hh"

namespace Nn {

/*
 * Abstract base class for scoring tokens within an ASR search algorithm.
 *
 * This class provides an interface for different types of label scorers in an ASR system.
 * Label Scorers compute the scores of tokens based on input features and a scoring context.
 * Children of this base class should represent various ASR model architectures and cover a
 * wide range of possibilities such as CTC, transducer, AED or other models.
 *
 * The usage is intended as follows:
 *  - Before or during the search, features can be added
 *  - At the beginning of search, `getInitialScoringContext` should be called
 *    and used for the first hypotheses
 *  - For all scoring contexts of active hypotheses in search, call `getScoreAccessor` on each or
 *    `getScoresAccessors` on the list (possibly utilizing batched computation) to construct
 *    ScoreAccessor objects.
 *    Note: If the LabelScorer is not able to produce scores for a given context (e.g. when
 *    not enough input features are available) it returns std::nullopt instead.
 *  - For each possible extension of the active hypotheses, check whether the LabelScorer
 *    handles the associated transiton type via `scoresTransition`. If this is true, get the
 *    label- and transition-score from the ScoreAccessor and use them to rank and prune the
 *    extensions.
 *  - For all hypotheses that survive pruning, the LabelScorer can compute a new scoring context
 *    that extends the previous scoring context of that hypothesis with a given successor token. This new
 *    scoring context can then be used as context in subsequent search steps.
 *  - After all features have been passed, the `signalNoMoreFeatures` function is called to inform
 *    the label scorer that it doesn't need to wait for more features and can score as much as possible.
 *    This is especially important when the label scorer internally uses an encoder or window with right
 *    context.
 *  - When all necessary scores for the current segment have been computed, the `reset` function is called
 *    to clean up any internal data (e.g. feature buffer) or reset flags of the LabelScorer. Afterwards
 *    it is ready to receive features for the next segment.
 *
 * Methods that may run a model return a `Core::Status`, or a `Core::Expected` if they produce a result.
 * After an error, the segment can't be continued and `reset` has to be called.
 *
 * Each concrete subclass internally implements a concrete type of scoring context which the outside
 * search algorithm is agnostic to. Depending on the model, this scoring context can consist of things like
 * the current timestep, a label history, a hidden state or other values.
 *
 * Multi-segment usage (e.g. by a `SearchAlgorithmV3` that decodes several segments in lockstep):
 *  - Label scorers that return true in `supportsMultipleSegments` can hold the inputs of several segments
 *    at the same time. Every segment is identified by a `SegmentId` chosen by the caller.
 *  - A segment is registered via `addSegment`, receives its inputs via `addSegmentInput(s)` and
 *    `signalNoMoreSegmentFeatures` and is released via `removeSegment`.
 *  - `getInitialSegmentScoringContext` returns the initial context of a segment. All contexts derived from it via
 *    `extendedScoringContext` belong to the same segment (see `ScoringContext::segment`).
 *  - `getScoreAccessors` may receive contexts of different segments in one call which allows batching the
 *    computations of all segments.
 *  - `cleanupCaches` receives the active contexts of all segments.
 *  - `extendedScoringContext` and the functions of the returned score accessors may be called in parallel from
 *    several threads for contexts of different segments, also while another function (e.g. `getScoreAccessors`
 *    for other segments) runs in another thread. They must therefore not modify data shared between segments,
 *    and the other functions must not modify shared data that these two read (e.g. per-segment data should be
 *    created in `addSegment`, not lazily). Statistics that they update must be thread-safe. All other functions
 *    are called from one thread at a time.
 *  - Statistics are accumulated over all segments since the last `reset` or `resetStatistics`.
 *  - The single-segment functions (`reset`, `addInput(s)`, `signalNoMoreFeatures` and `getInitialScoringContext`)
 *    act on the default segment, so single-segment search algorithms are not affected.
 * Label scorers that do not support multiple segments get default implementations of the multi-segment functions
 * that forward to the single-segment functions. They can be used by multi-segment search algorithms as long as
 * only one segment is decoded at a time.
 */
class LabelScorer : public virtual Core::Component,
                    public Core::ReferenceCounted {
public:
    LabelScorer(Core::Configuration const& config, TransitionPresetType defaultPreset = TransitionPresetType::NONE);
    virtual ~LabelScorer() = default;

    // Prepare the LabelScorer to receive the inputs of a new segment
    virtual void reset() = 0;

    // Log the statistics accumulated since the last `reset` or `resetStatistics`
    virtual void logStatistics() const = 0;

    // Clear the accumulated statistics (also of sub-scorers) without affecting the segments,
    // e.g. after a multi-segment search logged them for several segments
    virtual void resetStatistics() = 0;

    // Tells the LabelScorer that there will be no more input features coming in the current segment
    virtual Core::Status signalNoMoreFeatures() = 0;

    // Gets initial scoring context to use for the hypotheses in the first search step
    virtual Core::Expected<ScoringContextRef> getInitialScoringContext() = 0;

    // Creates a copy of the context in the request that is extended using the given token and transition type
    virtual Core::Expected<ScoringContextRef> extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) = 0;

    // Given a collection of currently active contexts, this function can clean up values in any internal caches
    // or buffers that are saved for scoring contexts which no longer are active.
    virtual void cleanupCaches(Core::CollapsedVector<ScoringContextRef> const& activeContexts) {};

    // Add a single input feature
    virtual Core::Status addInput(DataView const& input) = 0;

    // Add input features for multiple time steps at once
    virtual Core::Status addInputs(DataView const& input, size_t nTimesteps);

    // Perform scoring computation for a single context and return a score accessor
    // that allows retrieving the scores of specific labels or transition types as well
    // as the associated timeframe.
    // The score accessor is std::nullopt if the LabelScorer is not ready to score the context yet.
    virtual Core::Expected<std::optional<ScoreAccessorRef>> getScoreAccessor(ScoringContextRef scoringContext) = 0;

    // Same for a batch of contexts, possibly utilizing batched computation.
    virtual Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> getScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) = 0;

    // Check whether the given transition type can be scored by this LabelScorer
    inline bool scoresTransition(TransitionType transitionType) const {
        return enabledTransitions_.contains(transitionType);
    }

    // Return the set of all transition types that can get scored by this label scorer
    TransitionSet enabledTransitions() const;

    /*
     * Multi-segment interface
     */

    // Whether this LabelScorer can process several segments at the same time
    virtual bool supportsMultipleSegments() const;

    // Register a new segment and prepare to receive its inputs.
    // Default (single-segment LabelScorers): `reset`
    virtual void addSegment(SegmentId segment);

    // Release all data that is stored for the given segment. Contexts of this segment can't be scored afterwards.
    // Default (single-segment LabelScorers): no-op
    virtual void removeSegment(SegmentId segment);

    // Tells the LabelScorer that there will be no more input features coming for the given segment
    // Default (single-segment LabelScorers): `signalNoMoreFeatures`
    virtual Core::Status signalNoMoreSegmentFeatures(SegmentId segment);

    // Gets initial scoring context of the given segment
    // Default (single-segment LabelScorers): `getInitialScoringContext`
    virtual Core::Expected<ScoringContextRef> getInitialSegmentScoringContext(SegmentId segment);

    // Add a single input feature to the given segment
    // Default (single-segment LabelScorers): `addInput`
    virtual Core::Status addSegmentInput(SegmentId segment, DataView const& input);

    // Add input features for multiple time steps at once to the given segment
    // Default: loops over `addSegmentInput`, except for single-segment LabelScorers where it calls `addInputs`
    virtual Core::Status addSegmentInputs(SegmentId segment, DataView const& input, size_t nTimesteps);

protected:
    TransitionSet enabledTransitions_;
};

/*
 * Base class for LabelScorers that report their own timing and statistics.
 *
 * `reset` and `getScoreAccessor(s)` maintain the statistics and delegate to `resetInternal` and
 * `computeScoreAccessor(s)`, which subclasses implement instead.
 *
 * LabelScorers that only forward to sub-scorers derive from `LabelScorer` directly, so that they
 * neither pay for nor report statistics of their own.
 */
class StatTrackingLabelScorer : public LabelScorer {
public:
    StatTrackingLabelScorer(Core::Configuration const& config, TransitionPresetType defaultPreset = TransitionPresetType::NONE);

    void reset() final;
    void logStatistics() const override;
    void resetStatistics() final;

    Core::Expected<std::optional<ScoreAccessorRef>>              getScoreAccessor(ScoringContextRef scoringContext) final;
    Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> getScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) final;

protected:
    // Time spent in `computeScoreAccessor(s)`
    Core::StopWatch scoringTime_;

    // Time spent computing scores lazily inside score accessors, which may run in several threads (see the
    // multi-segment interface). Added to `scoring-time` when logging.
    mutable Core::ConcurrentStopWatch lazyScoringTime_;

    size_t numScoreAccessorsRequested_ = 0ul;
    // Scorers that compute lazily count from const paths, hence mutable.
    mutable size_t numScoreAccessorsComputed_ = 0ul;

    // Channel that `logStatistics` writes to. Disabled unless a target is configured.
    mutable Core::XmlChannel statisticsChannel_;

    // Reset the state that belongs to the concrete LabelScorer, e.g. input buffers and
    // segment-end flags. `reset` handles the statistics, so implementations must not touch them.
    virtual void resetInternal() = 0;

    // Clear the timers and statistics of the concrete LabelScorer. Called by `reset` and `resetStatistics`.
    virtual void resetStatisticsInternal() {}

    // Compute the score accessor for a single context.
    virtual Core::Expected<std::optional<ScoreAccessorRef>> computeScoreAccessor(ScoringContextRef scoringContext) = 0;

    // Same for a batch of contexts. By default loops over the single-context version;
    // override to exploit batched computation.
    virtual Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> computeScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts);

    // Hook for subclasses to break down `scoring-time`. Called inside that element, so only
    // timers whose intervals are contained in it belong here.
    virtual void logScoringBreakdown() const {}

    // Hook for subclasses to add statistics that are not part of `scoring-time`.
    virtual void logAdditionalStatistics() const {}

    // `getScoreAccessor(s)` counts one computation per request. Subclasses report requests that
    // needed none, because they were served from a cache or could not be scored.
    void countUncomputedAccessors(size_t num = 1ul) const;
};

}  // namespace Nn

#endif  // LABEL_SCORER_HH
