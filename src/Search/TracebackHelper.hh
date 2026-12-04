#ifndef SEARCH_TRACEBACK_HELPER_HH
#define SEARCH_TRACEBACK_HELPER_HH

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "Traceback.hh"

namespace Search {

inline Bliss::LemmaPronunciation* epsilonLemmaPronunciation() {
    return reinterpret_cast<Bliss::LemmaPronunciation*>(1);
}

inline Core::Ref<const Traceback> traceback(Core::Ref<LatticeTrace> end, Core::Ref<LatticeTrace> boundary) {
    Traceback* result = new Traceback();
    for (; end && end != boundary; end = end->predecessor) {
        result->push_back(*end);
    }
    std::reverse(result->begin(), result->end());
    return Core::ref(result);
}

inline Core::Ref<const LatticeTraceback> latticeTraceback(Core::Ref<const LatticeTrace> end, Core::Ref<const LatticeTrace> boundary) {
    LatticeTraceback* result = new LatticeTraceback();
    for (; end && end != boundary; end = end->predecessor) {
        result->push_back(end);
    }
    std::reverse(result->begin(), result->end());
    return Core::ref(result);
}

class RootTraceSearcher {
public:
    /*
     * `headTracesAreFixed`: whether the head traces in `traces` are never replaced. In some searches, the head trace of a
     * hypothesis may later be replaced by a copy with a different end time (ongoing label loops), so it doesn't qualify
     * as root trace.
     * `boundary`: a trace that all `traces` are expected to descend from, e.g. the previous root trace. The search only
     * walks back to it instead of to the start of the traces.
     */
    RootTraceSearcher(std::vector<Core::Ref<LatticeTrace>> const& traces, bool headTracesAreFixed = false, LatticeTrace const* boundary = nullptr)
            : rootTrace_(nullptr) {
        if (not addTraces(traces, boundary)) {
            // Some trace doesn't descend from `boundary`. E.g. if no hypothesis reached sentence-end and the sentence-end
            // fallback is off, `LexiconfreeRNNTTimesyncBeamSearch::finishSegment` replaces the beam by a fresh
            // hypothesis. Walk back to the start instead.
            addTraces(traces, nullptr);
        }
        if (not rootTrace_) {
            return;
        }

        TraceDesc     desc       = traces_[rootTrace_];
        LatticeTrace* prev_trace = rootTrace_;
        while (desc.followers.size() == 1 && !desc.has_active_hyps) {  // can not be sure if current root trace still has active state
            LatticeTrace* follower = desc.followers.front();
            if (traces_[follower].has_active_hyps and not headTracesAreFixed) {
                break;
            }
            prev_trace = rootTrace_;
            rootTrace_ = follower;
            desc       = traces_[rootTrace_];
        }

        for (LatticeTrace* follower : desc.followers) {
            // when follower is an epsilon transition, the trace is not yet stable
            if (follower->pronunciation == epsilonLemmaPronunciation()) {
                rootTrace_ = prev_trace;
                break;
            }
        }
    }

    LatticeTrace* rootTrace() const {
        return rootTrace_;
    }

private:
    /*
     * Collect the traces from each of `traces` back to `boundary`, or to the start if `boundary` is null.
     * Returns false if some trace doesn't descend from a non-null `boundary`.
     */
    bool addTraces(std::vector<Core::Ref<LatticeTrace>> const& traces, LatticeTrace const* boundary) {
        traces_.clear();
        rootTrace_ = nullptr;
        for (auto const& head : traces) {
            LatticeTrace* follower = nullptr;
            for (LatticeTrace* trace = head.get();; trace = trace->predecessor.get()) {
                auto [it, isNew] = traces_.try_emplace(trace);
                TraceDesc& desc  = it->second;
                if (follower) {
                    desc.followers.push_back(follower);
                }
                else {
                    desc.has_active_hyps = true;
                }
                if (not isNew) {
                    break;
                }
                if (trace == boundary) {
                    rootTrace_ = trace;
                    break;
                }
                if (not trace->predecessor) {
                    if (boundary) {
                        return false;
                    }
                    rootTrace_ = trace;
                    break;
                }
                follower = trace;
            }
        }
        return true;
    }

    struct TraceDesc {
        std::vector<LatticeTrace*> followers;
        bool                       has_active_hyps = false;
    };

    std::unordered_map<LatticeTrace*, TraceDesc> traces_;
    LatticeTrace*                                rootTrace_;
};

/*
 * Common prefix of the hypotheses of a segment and the traceback to it. Each call only walks back to the common prefix
 * of the previous call, so its cost doesn't grow with the length of the segment. Call `reset` at the start of a segment.
 */
class CommonPrefixCache {
public:
    void reset() {
        prefix_.reset();
        prefixTracebackEnd_.reset();
        prefixTraceback_.clear();
    }

    // Common prefix of `traces`, see `RootTraceSearcher`. Empty if `traces` is empty.
    Core::Ref<LatticeTrace> commonPrefix(std::vector<Core::Ref<LatticeTrace>> const& traces, bool headTracesAreFixed = false) {
        RootTraceSearcher searcher(traces, headTracesAreFixed, prefix_.get());
        prefix_ = searcher.rootTrace() ? Core::Ref<LatticeTrace>(searcher.rootTrace()) : Core::Ref<LatticeTrace>();
        return prefix_;
    }

    // Traceback from the start to `end`. Reuses the traceback of the last common prefix if `end` descends from it.
    Core::Ref<Traceback> traceback(Core::Ref<const LatticeTrace> const& end) {
        updatePrefixTraceback();
        auto                 suffix = latticeTraceback(end, prefix_);
        Core::Ref<Traceback> result(new Traceback());
        if (prefix_ and (suffix->empty() ? end == prefix_ : suffix->front()->predecessor == prefix_)) {
            *result = prefixTraceback_;
        }
        for (auto const& trace : *suffix) {
            result->push_back(*trace);
        }
        return result;
    }

private:
    Core::Ref<LatticeTrace>       prefix_;
    Core::Ref<const LatticeTrace> prefixTracebackEnd_;  // Last trace in `prefixTraceback_`
    Traceback                     prefixTraceback_;

    void updatePrefixTraceback() {
        if (prefixTracebackEnd_ == prefix_) {
            return;
        }
        auto added = latticeTraceback(prefix_, prefixTracebackEnd_);
        if (not prefixTracebackEnd_ or added->empty() or added->front()->predecessor != prefixTracebackEnd_) {
            // `latticeTraceback` walked back to the start
            prefixTraceback_.clear();
        }
        for (auto const& trace : *added) {
            prefixTraceback_.push_back(*trace);
        }
        prefixTracebackEnd_ = prefix_;
    }
};

}  // namespace Search

#endif  // SEARCH_TRACEBACK_HELPER_HH
