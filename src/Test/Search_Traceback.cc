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

#include <string>

#include <Search/SearchV2.hh>
#include <Search/Traceback.hh>
#include <Search/TracebackHelper.hh>
#include <Test/UnitTest.hh>

namespace {

using Search::LatticeTrace;
using Trace = Core::Ref<LatticeTrace>;

Trace start() {
    return Core::ref(new LatticeTrace(0, {0, 0}, {}));
}

Trace extend(Trace const& predecessor, Speech::TimeframeIndex time) {
    return Core::ref(new LatticeTrace(predecessor, nullptr, time, {0, 0}, {}));
}

// End times of the traceback items, e.g. "0 1 2"
template<class TracebackRef>
std::string times(TracebackRef const& traceback) {
    std::string result;
    for (auto const& item : *traceback) {
        result += (result.empty() ? "" : " ") + std::to_string(item.time);
    }
    return result;
}

// Search without decoding, to call the `cutTracesBefore` of `SearchAlgorithmV2`
class CuttingSearch : public Search::SearchAlgorithmV2 {
public:
    CuttingSearch()
            : Core::Component(Core::Configuration()), Search::SearchAlgorithmV2(Core::Configuration()) {}

    Speech::ModelCombination::Mode requiredModelCombination() const override {
        return Speech::ModelCombination::complete;
    }
    bool setModelCombination(Speech::ModelCombination const&) override {
        return true;
    }
    Core::Status enterSegment(Bliss::SpeechSegment const*) override {
        return {};
    }
    Core::Status finishSegment() override {
        return {};
    }
    Core::Status putFeature(Nn::DataView const&) override {
        return {};
    }
    Core::Status putFeatures(Nn::DataView const&, size_t) override {
        return {};
    }
    Core::Ref<const Search::Traceback> getCurrentBestTraceback() const override {
        return {};
    }
    Core::Ref<const Search::LatticeAdaptor> getCurrentBestWordLattice() const override {
        return {};
    }
    Core::Ref<const LatticeTrace> getCurrentBestLatticeTrace() const override {
        return {};
    }
    Core::Ref<const LatticeTrace> getCommonPrefix() const override {
        return {};
    }
    Core::Expected<bool> decodeStep() override {
        return false;
    }
};

}  // namespace

TEST(Search, Traceback, PerformTracebackRunsFromStartToEnd) {
    auto t = extend(extend(extend(start(), 1), 2), 3);

    EXPECT_EQ(times(t->performTraceback()), std::string("0 1 2 3"));
}

TEST(Search, Traceback, ReleasingAChainKeepsTracesThatAreStillReferenced) {
    auto root   = start();
    auto shared = extend(extend(root, 1), 2);
    {
        auto head = extend(extend(shared, 3), 4);
    }

    EXPECT_EQ(times(shared->performTraceback()), std::string("0 1 2"));
}

TEST(Search, Traceback, LongChainDoesNotOverflowTheStack) {
    // Deep enough to overflow the default 8 MB stack with one stack frame per trace
    size_t const length = 1000000ul;
    auto         head   = start();
    for (size_t time = 1ul; time < length; ++time) {
        head = extend(head, time);
    }

    EXPECT_EQ(head->performTraceback()->size(), length);
    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({head}, true).get(), head.get());
    head.reset();  // Releases the chain
}

TEST(Search, Traceback, CommonPrefixIsTheLastTraceSharedByAllHypotheses) {
    auto shared = extend(extend(start(), 1), 2);
    auto a      = extend(shared, 3);
    auto b      = extend(shared, 4);

    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({a, b}).get(), shared.get());
}

TEST(Search, Traceback, CommonPrefixAdvancesFromThePreviousPrefix) {
    auto first = extend(extend(start(), 1), 2);
    auto a     = extend(first, 3);
    auto b     = extend(first, 4);

    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({a, b}).get(), first.get());

    auto second = extend(a, 5);
    auto c      = extend(second, 6);
    auto d      = extend(second, 7);
    EXPECT_EQ(cache.commonPrefix({c, d}).get(), second.get());
}

TEST(Search, Traceback, CommonPrefixOfHypothesesThatDontShareThePreviousPrefix) {
    auto first = extend(extend(start(), 1), 2);

    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({extend(first, 3), extend(first, 4)}).get(), first.get());

    // E.g. the beam was replaced by a fresh hypothesis
    auto other = extend(start(), 5);
    auto a     = extend(other, 6);
    auto b     = extend(other, 7);
    EXPECT_EQ(cache.commonPrefix({a, b}).get(), other.get());
}

TEST(Search, Traceback, CommonPrefixExcludesReplaceableHeadTraces) {
    auto shared = extend(extend(start(), 1), 2);
    auto head   = extend(shared, 3);
    auto a      = extend(head, 4);

    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({head, a}).get(), shared.get());
    EXPECT_EQ(cache.commonPrefix({head, a}, true).get(), head.get());
}

TEST(Search, Traceback, CommonPrefixAfterACutAtThePreviousPrefix) {
    auto first = extend(extend(start(), 1), 2);
    auto a     = extend(first, 3);
    auto b     = extend(first, 4);

    Search::CommonPrefixCache cache;
    auto                      prefix = cache.commonPrefix({a, b});
    CuttingSearch().cutTracesBefore(prefix);
    EXPECT_EQ(times(a->performTraceback()), std::string("2 3"));

    auto second = extend(a, 5);
    auto c      = extend(second, 6);
    auto d      = extend(second, 7);
    EXPECT_EQ(cache.commonPrefix({c, d}).get(), second.get());
    EXPECT_EQ(times(second->performTraceback()), std::string("2 3 5"));
}

TEST(Search, Traceback, CommonPrefixAfterACutBeyondThePreviousPrefix) {
    auto first = extend(extend(start(), 1), 2);

    Search::CommonPrefixCache cache;
    EXPECT_EQ(cache.commonPrefix({extend(first, 3), extend(first, 4)}).get(), first.get());

    // A common prefix that the cache hasn't returned
    auto later = extend(extend(first, 3), 5);
    auto a     = extend(later, 6);
    auto b     = extend(later, 7);
    CuttingSearch().cutTracesBefore(later);

    EXPECT_EQ(cache.commonPrefix({a, b}).get(), later.get());
    EXPECT_EQ(times(a->performTraceback()), std::string("5 6"));
}

TEST(Search, Traceback, CutDropsHistoryKeptByRecombinedHypotheses) {
    auto old = extend(start(), 1);
    auto cut = extend(old, 2);
    // Hypotheses that branched off before `cut` and were recombined into `cut` and into a later trace
    cut->sibling  = extend(old, 2);
    auto head     = extend(cut, 3);
    head->sibling = extend(extend(old, 2), 3);
    EXPECT_EQ(old->refCount(), 4u);

    Search::cutHistoryBefore(*cut, {head});

    EXPECT_EQ(old->refCount(), 1u);  // Only held here
    EXPECT_EQ(times(head->performTraceback()), std::string("2 3"));
}

TEST(Search, Traceback, DefaultCutDropsTheSiblingsOfTheCutTrace) {
    auto old     = extend(start(), 1);
    auto cut     = extend(old, 2);
    cut->sibling = extend(old, 2);

    CuttingSearch().cutTracesBefore(cut);

    EXPECT_EQ(old->refCount(), 1u);
}
