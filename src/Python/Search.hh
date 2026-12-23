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

#include <Core/Expected.hh>
#include <Flf/LatticeHandler.hh>
#include <Flf/Lexicon.hh>
#include <Search/SearchV2.hh>
#include <Search/SearchV3.hh>

#include "Features.hh"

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
    Core::Status putFeature(Python::Features const& feature);

    // Pass an array of features of shape [T, F] or [1, T, F]
    Core::Status putFeatures(Python::Features const& features);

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

    // Convenience function to recognize a full segment given all the features as a tensor of shape [T, F]
    // Returns the recognition result
    Core::Expected<Traceback> recognizeSegment(Python::Features const& features, std::string const& name = "");

    // Convenience function to recognize a full segment given all the features as a tensor of shape [T, F]
    // Returns a n-best list of recognition results
    Core::Expected<std::vector<Traceback>> recognizeSegmentNBest(Python::Features const& features, size_t nBestSize, std::string const& name = "");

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

    // Close the currently open `segment` log element, if there is one
    void closeSegmentLog();
};

/*
 * Search on several segments at the same time, see `Search::SearchAlgorithmV3`.
 */
class BatchedSearchAlgorithm : public Core::Component {
public:
    typedef Search::SearchAlgorithmV3::SegmentHandle SegmentHandle;

    static Core::Expected<std::unique_ptr<BatchedSearchAlgorithm>> create(const Core::Configuration& c);

    size_t                        maxActiveSegments() const;
    Core::Expected<SegmentHandle> addSegment(std::string const& name);
    Core::Status                  putFeatures(SegmentHandle segment, Python::Features const& features);
    Core::Status                  signalNoMoreFeatures(SegmentHandle segment);

    // Add complete segments from padded features of shape [B, T, F], of which segment i has `lengths[i]` frames.
    // Adds either all segments or none.
    Core::Expected<std::vector<SegmentHandle>> addSegments(Python::Features const& features, std::vector<size_t> const& lengths);

    Core::Expected<bool> decodeStep();
    bool                 isFinished(SegmentHandle segment) const;
    Traceback            getCurrentBestTraceback(SegmentHandle segment) const;
    void                 removeSegment(SegmentHandle segment);

private:
    Core::Status addCompleteSegment(Nn::DataView const& features, size_t nFrames, std::vector<SegmentHandle>& segments);

    BatchedSearchAlgorithm(const Core::Configuration& c, std::unique_ptr<Search::SearchAlgorithmV3> searchAlgorithm);

    std::unique_ptr<Search::SearchAlgorithmV3> searchAlgorithm_;
    Speech::ModelCombination                   modelCombination_;
};

#endif  // _PYTHON_SEARCH_HH
