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

#ifndef _PYTHON_SEARCH_HH
#define _PYTHON_SEARCH_HH

#include <functional>
#include <map>
#include <optional>

#include <Core/Expected.hh>
#include <Flf/LatticeHandler.hh>
#include <Flf/Lexicon.hh>
#include <Search/SearchV2.hh>
#include <Search/SearchV3.hh>

#pragma push_macro("ensure")  // Macro duplication in numpy.h
#undef ensure
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#pragma pop_macro("ensure")

namespace py = pybind11;

struct TracebackItem {
    std::string lemma;
    f32         amScore;
    f32         lmScore;
    u32         startTime;
    u32         endTime;
};

typedef std::vector<TracebackItem> Traceback;

/*
 * Methods that run the search return an error if it fails. After an error, the current segment can't be continued:
 * until the next `enterSegment`, all other calls return this error without running the search.
 */
class SearchAlgorithm : public Core::Component {
public:
    SearchAlgorithm(const Core::Configuration& c);

    // Closes a segment that is still open so the log stays well-formed.
    ~SearchAlgorithm();

    // Return the model combination used by the search.
    Speech::ModelCombination& modelCombination();

    // Call at the beginning of a new segment.
    // Opens a `segment` element in the log that groups everything logged until `finishSegment`.
    // `name` only identifies the segment in the log and may be empty.
    Core::Status enterSegment(std::string const& name = "");

    // Call after all features of the current segment have been passed
    Core::Status finishSegment();

    // Pass a feature array of shape [F] or [1, F]
    Core::Status putFeature(py::array_t<f32> const& feature);

    // Pass an array of features of shape [T, F] or [1, T, F]
    Core::Status putFeatures(py::array_t<f32> const& features);

    // Return the current best result. May contain unstable results.
    // The getters below decode first.
    Core::Expected<Traceback> getCurrentBestTraceback();

    // Return the current stable result, i.e. common prefix of all current search hypotheses.
    Core::Expected<Traceback> getCommonPrefix();

    // Drop the search history before the result of the last `getCommonPrefix` call, to keep it bounded in long segments.
    // Afterwards, tracebacks of this segment only contain the words after that prefix. N-best lists of this segment only
    // reach back to that prefix, and their times are shifted by its time.
    Core::Status cutTracesBeforeCommonPrefix();

    // Return the current best n-best list. May contain unstable results.
    Core::Expected<std::vector<Traceback>> getCurrentNBestList(size_t nBestSize);

    // Prompts per prompt group of prefix speech LM label scorers (`prompt-group`): group -> prompt
    typedef std::map<std::string, std::vector<s32>> GroupPrompts;
    // Activation steering vectors of shape [K, F] for prefix speech LM label scorers (see `setSteering` there)
    typedef py::array_t<f32, py::array::c_style | py::array::forcecast> SteeringVectors;

    // Convenience function to recognize a full segment given all the features as a tensor of shape [T, F]
    // The optional prompts override the prompts of prefix speech LM label scorers for this segment (the group prompts
    // those of the label scorers of the respective `prompt-group`), the optional target sequence sets the target sequence
    // of forced-sequence label scorers and the optional steering vectors set the activation steering of the prefix
    // speech LM label scorers of the default prompt group.
    // Returns the recognition result
    Core::Expected<Traceback> recognizeSegment(py::array_t<f32> const&                features,
                                               std::string const&                     name                = "",
                                               std::optional<std::vector<s32>> const& initialPrompt       = std::nullopt,
                                               std::optional<std::vector<s32>> const& suffixPrompt        = std::nullopt,
                                               std::optional<std::vector<s32>> const& targetSequence      = std::nullopt,
                                               GroupPrompts const&                    groupInitialPrompts = {},
                                               GroupPrompts const&                    groupSuffixPrompts  = {},
                                               std::optional<SteeringVectors> const&  steering            = std::nullopt);

    // Convenience function to recognize a full segment given all the features as a tensor of shape [T, F]
    // Returns a n-best list of recognition results
    Core::Expected<std::vector<Traceback>> recognizeSegmentNBest(py::array_t<f32> const&                features,
                                                                 size_t                                 nBestSize,
                                                                 std::string const&                     name                = "",
                                                                 std::optional<std::vector<s32>> const& initialPrompt       = std::nullopt,
                                                                 std::optional<std::vector<s32>> const& suffixPrompt        = std::nullopt,
                                                                 std::optional<std::vector<s32>> const& targetSequence      = std::nullopt,
                                                                 GroupPrompts const&                    groupInitialPrompts = {},
                                                                 GroupPrompts const&                    groupSuffixPrompts  = {},
                                                                 std::optional<SteeringVectors> const&  steering            = std::nullopt);

private:
    std::unique_ptr<Flf::LatticeHandler>       latticeHandler_;
    std::unique_ptr<Search::SearchAlgorithmV2> searchAlgorithm_;
    Flf::LexiconRef                            lexicon_;
    Speech::ModelCombination                   modelCombination_;

    Core::Status status_;  // Error of the current segment, if any

    Core::Ref<Search::LatticeTrace const> lastCommonPrefix_;  // Result of the last `getCommonPrefix` call in this segment
    Core::Ref<Search::LatticeTrace const> cutTrace_;          // Where the history of this segment was last cut, if it was

    bool   segmentOpen_  = false;  // Whether a `segment` log element is currently open
    size_t segmentIndex_ = 0ul;    // Running index of the current segment, used to identify it in the log

    // Decode as many steps as possible, unless the current segment already failed
    Core::Status decode();

    // Runs `f`, a call into the search that may run python code (e.g. a python label scorer). Python exceptions that
    // are not turned into an error, such as `KeyboardInterrupt`, leave the search in the middle of a step: the segment
    // is then cancelled before the exception is passed on, so that it can't be continued until the next `enterSegment`.
    template<typename F>
    auto interruptible(F&& f) -> decltype(f());

    Traceback searchTracebackToPythonTraceback(Core::Ref<Search::Traceback const> traceback);

    // Close the currently open `segment` log element, if there is one
    void closeSegmentLog();
};

/*
 * Recognition of several segments at the same time with a `Search::SearchAlgorithmV3`.
 *
 * Segments are identified by handles. The low-level functions mirror the `SearchAlgorithmV3` interface:
 * `add_segment` -> `put_features` -> `signal_no_more_features` and `decode_step`/`decode_many_steps` which advance all
 * active segments together. Results of finished segments can be retrieved via `get_current_best_traceback`.
 * Unlike `SearchAlgorithm`, retrieving results does not decode any further.
 * Methods that run the search return an error if it fails; the active segments can't be continued afterwards.
 *
 * The convenience functions `recognize_segments(_n_best)` recognize a list of segments with continuous batching:
 * up to `max_active_segments` segments are decoded at the same time and whenever a segment is finished, the next one
 * is added.
 */
class BatchedSearchAlgorithm : public Core::Component {
public:
    typedef Search::SearchAlgorithmV3::SegmentHandle SegmentHandle;

    // Optional prompts with one entry per segment
    typedef std::optional<std::vector<std::vector<s32>>> Prompts;
    // Prompts per prompt group of prefix speech LM label scorers (`prompt-group`): group -> one prompt per segment
    typedef std::map<std::string, std::vector<std::vector<s32>>> GroupPrompts;
    // Optional activation steering vectors of shape [K, F] per segment (None: not steered)
    typedef std::optional<std::vector<std::optional<SearchAlgorithm::SteeringVectors>>> Steering;

    BatchedSearchAlgorithm(const Core::Configuration& c);

    // Return the model combination used by the search.
    Speech::ModelCombination& modelCombination();

    // Maximum number of segments that can be decoded at the same time
    size_t maxActiveSegments() const;

    // Number of segments that have been added and are not finished yet
    size_t numActiveSegments() const;

    // Add a new segment and return its handle
    Core::Expected<SegmentHandle> addSegment(std::string const& name);

    // Call after all features of the segment have been passed
    Core::Status signalNoMoreFeatures(SegmentHandle segment);

    // Pass a feature array of shape [F] or [1, F] of the segment
    Core::Status putFeature(SegmentHandle segment, py::array_t<f32> const& feature);

    // Pass an array of features of shape [T, F] or [1, T, F] of the segment
    Core::Status putFeatures(SegmentHandle segment, py::array_t<f32> const& features);

    // Decode one step for the active segments (with pipelining only for one group). Returns whether anything changed.
    Core::Expected<bool> decodeStep();

    // Decode as far as possible for all active segments. Returns the number of `decodeStep` calls that made progress.
    Core::Expected<unsigned> decodeManySteps();

    // Whether the search of the segment is finished
    bool isFinished(SegmentHandle segment) const;

    // Release all data of the segment
    void removeSegment(SegmentHandle segment);

    // Handles of all segments that have not been removed yet
    std::vector<SegmentHandle> segments() const;

    // Return the current best result of the segment. May contain unstable results if the segment is not finished.
    Traceback getCurrentBestTraceback(SegmentHandle segment);

    // Return the current stable result of the segment, i.e. common prefix of all current search hypotheses.
    Traceback getCommonPrefix(SegmentHandle segment);

    // Return the current best n-best list of the segment. May contain unstable results if the segment is not finished.
    std::vector<Traceback> getCurrentNBestList(SegmentHandle segment, size_t nBestSize);

    // Convenience function to recognize several segments given their features as tensors of shape [T, F] each.
    // Decodes up to `maxActiveSegments()` segments at the same time. `names` (only used for logging) is either empty
    // or has one entry per segment. The optional prompts override the prompts of prefix speech LM label scorers per segment
    // (the group prompts those of the label scorers of the respective `prompt-group`), the optional target sequences set
    // the target sequences of forced-sequence label scorers per segment. The optional steering vectors (one [K, F] array or
    // None per segment) set the activation steering of the prefix speech LM label scorers of the default prompt group.
    // Returns the recognition results in the order of the inputs.
    Core::Expected<std::vector<Traceback>> recognizeSegments(std::vector<py::array_t<f32>> const& features,
                                                             std::vector<std::string> const&      names               = {},
                                                             Prompts const&                       initialPrompts      = std::nullopt,
                                                             Prompts const&                       suffixPrompts       = std::nullopt,
                                                             Prompts const&                       targetSequences     = std::nullopt,
                                                             GroupPrompts const&                  groupInitialPrompts = {},
                                                             GroupPrompts const&                  groupSuffixPrompts  = {},
                                                             Steering const&                      steering            = std::nullopt);

    // Same as `recognizeSegments` but returns a n-best list of recognition results for each segment.
    Core::Expected<std::vector<std::vector<Traceback>>> recognizeSegmentsNBest(std::vector<py::array_t<f32>> const& features,
                                                                               size_t                               nBestSize,
                                                                               std::vector<std::string> const&      names               = {},
                                                                               Prompts const&                       initialPrompts      = std::nullopt,
                                                                               Prompts const&                       suffixPrompts       = std::nullopt,
                                                                               Prompts const&                       targetSequences     = std::nullopt,
                                                                               GroupPrompts const&                  groupInitialPrompts = {},
                                                                               GroupPrompts const&                  groupSuffixPrompts  = {},
                                                                               Steering const&                      steering            = std::nullopt);

private:
    std::unique_ptr<Flf::LatticeHandler>       latticeHandler_;
    std::unique_ptr<Search::SearchAlgorithmV3> searchAlgorithm_;
    Flf::LexiconRef                            lexicon_;
    Speech::ModelCombination                   modelCombination_;

    // Recognize the segments with continuous batching and call `storeResult` for each segment once it is finished
    Core::Status recognizeSegments(std::vector<py::array_t<f32>> const&              features,
                                   std::vector<std::string> const&                   names,
                                   Prompts const&                                    initialPrompts,
                                   Prompts const&                                    suffixPrompts,
                                   Prompts const&                                    targetSequences,
                                   GroupPrompts const&                               groupInitialPrompts,
                                   GroupPrompts const&                               groupSuffixPrompts,
                                   Steering const&                                   steering,
                                   std::function<void(size_t, SegmentHandle)> const& storeResult);
};

#endif  // _PYTHON_SEARCH_HH

