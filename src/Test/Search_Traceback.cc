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

TEST(Search, Traceback, CachedTracebackWithoutCommonPrefix) {
    Search::CommonPrefixCache cache;

    EXPECT_EQ(times(cache.traceback(extend(extend(start(), 1), 2))), std::string("0 1 2"));
}

TEST(Search, Traceback, CachedTracebackThroughTheCommonPrefix) {
    auto first = extend(extend(start(), 1), 2);
    auto a     = extend(first, 3);
    auto b     = extend(first, 4);

    Search::CommonPrefixCache cache;
    cache.commonPrefix({a, b});
    EXPECT_EQ(times(cache.traceback(a)), std::string("0 1 2 3"));
    EXPECT_EQ(times(cache.traceback(b)), std::string("0 1 2 4"));

    auto second = extend(extend(a, 5), 6);
    auto c      = extend(second, 7);
    auto d      = extend(second, 8);
    cache.commonPrefix({c, d});
    EXPECT_EQ(times(cache.traceback(c)), std::string("0 1 2 3 5 6 7"));
    EXPECT_EQ(times(cache.traceback(second)), std::string("0 1 2 3 5 6"));
}

TEST(Search, Traceback, CachedTracebackOfATraceOutsideTheCommonPrefix) {
    auto first = extend(extend(start(), 1), 2);

    Search::CommonPrefixCache cache;
    cache.commonPrefix({extend(first, 3), extend(first, 4)});
    EXPECT_EQ(times(cache.traceback(extend(first, 5))), std::string("0 1 2 5"));
    EXPECT_EQ(times(cache.traceback(extend(start(), 6))), std::string("0 6"));
    EXPECT_EQ(times(cache.traceback(extend(first, 7))), std::string("0 1 2 7"));
}

TEST(Search, Traceback, CachedTracebackAfterTheCommonPrefixMovedToAnotherChain) {
    auto first = extend(extend(start(), 1), 2);
    auto a     = extend(first, 3);

    Search::CommonPrefixCache cache;
    cache.commonPrefix({a, extend(first, 4)});
    EXPECT_EQ(times(cache.traceback(a)), std::string("0 1 2 3"));

    // E.g. the beam was replaced by a fresh hypothesis
    auto other = extend(start(), 5);
    auto b     = extend(other, 6);
    cache.commonPrefix({b, extend(other, 7)});
    EXPECT_EQ(times(cache.traceback(b)), std::string("0 5 6"));
}

TEST(Search, Traceback, CachedTracebackAfterReset) {
    auto first = extend(extend(start(), 1), 2);

    Search::CommonPrefixCache cache;
    cache.commonPrefix({extend(first, 3), extend(first, 4)});
    cache.reset();
    auto other = extend(start(), 5);
    cache.commonPrefix({extend(other, 6), extend(other, 7)});

    EXPECT_EQ(times(cache.traceback(extend(other, 8))), std::string("0 5 8"));
}
