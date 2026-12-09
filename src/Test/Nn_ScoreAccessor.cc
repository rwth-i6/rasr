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
#include <utility>
#include <vector>

#include <Core/Types.hh>
#include <Nn/LabelScorer/ScoreAccessor.hh>
#include <Test/UnitTest.hh>

namespace Nn {

namespace {

// Accessor whose `getScore` returns 100 + label, to tell fallback scores apart from view scores
class FallbackScoreAccessor : public ScoreAccessor {
public:
    Score getScore(TransitionType transitionType, LabelIndex labelIndex) const override {
        return 100.0 + labelIndex;
    }
};

std::vector<std::pair<LabelIndex, Score>> collect(ScoreSpan const& span) {
    std::vector<std::pair<LabelIndex, Score>> result;
    span.forEach([&](LabelIndex label, Score score) { result.emplace_back(label, score); });
    return result;
}

}  // namespace

TEST(Nn, ScoreSpan, Dense) {
    std::vector<Score> a = {1.0, 2.0, 3.0};
    std::vector<Score> b = {10.0, 20.0, 30.0};
    ScoreSpan          span(std::vector<ScoreTerm>{{.scores = a}, {.scores = b, .scale = 0.5}});

    EXPECT_DOUBLE_EQ(*span.score(1), 12.0, 1e-6);
    EXPECT_FALSE(span.score(3).has_value());

    auto all = collect(span);
    EXPECT_EQ(all.size(), 3ul);
    EXPECT_EQ(all[2].first, static_cast<LabelIndex>(2));
    EXPECT_DOUBLE_EQ(all[2].second, 18.0, 1e-6);
}

TEST(Nn, ScoreSpan, Sparse) {
    std::vector<LabelIndex> labels = {2, 5, 9};
    std::vector<Score>      scores = {0.5, 1.5, 2.5};
    ScoreSpan               span(std::span<LabelIndex const>(labels), ScoreTerm{.scores = scores, .scale = 2.0});

    EXPECT_DOUBLE_EQ(*span.score(5), 3.0, 1e-6);
    EXPECT_FALSE(span.score(0).has_value());
    EXPECT_FALSE(span.score(6).has_value());
    EXPECT_FALSE(span.score(10).has_value());

    auto all = collect(span);
    EXPECT_EQ(all.size(), 3ul);
    EXPECT_EQ(all[0].first, static_cast<LabelIndex>(2));
    EXPECT_EQ(all[2].first, static_cast<LabelIndex>(9));
    EXPECT_DOUBLE_EQ(all[2].second, 5.0, 1e-6);
}

TEST(Nn, ScoreSpan, EmptySparse) {
    std::vector<LabelIndex> labels;
    std::vector<Score>      scores;
    ScoreSpan               span(std::span<LabelIndex const>(labels), ScoreTerm{.scores = scores});

    EXPECT_FALSE(span.score(0).has_value());
    EXPECT_EQ(collect(span).size(), 0ul);
}

TEST(Nn, ScoreSpan, ScaleAndAddTerms) {
    std::vector<Score>      a      = {1.0, 2.0};
    std::vector<Score>      b      = {10.0, 20.0};
    std::vector<Score>      c      = {1.0, 2.0, 3.0};
    std::vector<LabelIndex> labels = {0, 1};

    ScoreSpan dense(ScoreTerm{.scores = a});
    dense.scale(-1.0);
    EXPECT_DOUBLE_EQ(*dense.score(1), -2.0, 1e-6);
    EXPECT_TRUE(dense.addTerms(ScoreSpan(ScoreTerm{.scores = b})));
    EXPECT_DOUBLE_EQ(*dense.score(1), 18.0, 1e-6);

    // Different size or sparse: not added
    EXPECT_FALSE(dense.addTerms(ScoreSpan(ScoreTerm{.scores = c})));
    EXPECT_FALSE(dense.addTerms(ScoreSpan(std::span<LabelIndex const>(labels), ScoreTerm{.scores = b})));
    EXPECT_DOUBLE_EQ(*dense.score(1), 18.0, 1e-6);
}

TEST(Nn, ScoreSpan, SumDense) {
    std::vector<Score>      a = {1.0, 2.0};
    std::vector<Score>      b = {10.0, 20.0};
    std::vector<Score>      c = {1.0, 2.0, 3.0};
    std::vector<LabelIndex> labelStorage;
    std::vector<Score>      scoreStorage;

    auto sum = ScoreSpan::sum({ScoreSpan(ScoreTerm{.scores = a}), ScoreSpan(ScoreTerm{.scores = b})}, labelStorage, scoreStorage);
    EXPECT_TRUE(sum.has_value());
    EXPECT_DOUBLE_EQ(*sum->score(1), 22.0, 1e-6);
    EXPECT_FALSE(sum->score(2).has_value());

    // Dense views over different labels can't be summed
    EXPECT_FALSE(ScoreSpan::sum({ScoreSpan(ScoreTerm{.scores = a}), ScoreSpan(ScoreTerm{.scores = c})}, labelStorage, scoreStorage).has_value());
}

TEST(Nn, ScoreSpan, SumSparse) {
    std::vector<Score>      dense   = {1.0, 2.0, 3.0, 4.0, Core::Type<Score>::max, 6.0};
    std::vector<LabelIndex> labelsA = {1, 3, 4, 5};
    std::vector<Score>      scoresA = {0.1, 0.3, 0.4, 0.5};
    std::vector<LabelIndex> labelsB = {0, 1, 4, 5};
    std::vector<Score>      scoresB = {0.0, 0.01, 0.04, 0.05};
    std::vector<LabelIndex> labelStorage;
    std::vector<Score>      scoreStorage;

    auto sum = ScoreSpan::sum({ScoreSpan(ScoreTerm{.scores = dense}),
                               ScoreSpan(std::span<LabelIndex const>(labelsA), ScoreTerm{.scores = scoresA}),
                               ScoreSpan(std::span<LabelIndex const>(labelsB), ScoreTerm{.scores = scoresB})},
                              labelStorage, scoreStorage);
    EXPECT_TRUE(sum.has_value());

    // Labels covered by all views (1, 4, 5), minus 4 whose dense score is infinite
    auto all = collect(*sum);
    EXPECT_EQ(all.size(), 2ul);
    EXPECT_EQ(all[0].first, static_cast<LabelIndex>(1));
    EXPECT_DOUBLE_EQ(all[0].second, 2.11, 1e-5);
    EXPECT_EQ(all[1].first, static_cast<LabelIndex>(5));
    EXPECT_DOUBLE_EQ(all[1].second, 6.55, 1e-5);
    EXPECT_FALSE(sum->score(0).has_value());
    EXPECT_FALSE(sum->score(3).has_value());
}

TEST(Nn, ScoreSpan, LookupScoreFallsBackToGetScore) {
    ScoreAccessorRef        accessor(new FallbackScoreAccessor());
    std::vector<LabelIndex> labels = {4};
    std::vector<Score>      scores = {7.0};

    std::optional<ScoreSpan> sparse = ScoreSpan(std::span<LabelIndex const>(labels), ScoreTerm{.scores = scores});
    EXPECT_DOUBLE_EQ(lookupScore(sparse, accessor, TransitionType::LABEL_TO_LABEL, 4), 7.0, 1e-6);
    EXPECT_DOUBLE_EQ(lookupScore(sparse, accessor, TransitionType::BLANK_LOOP, 3), 103.0, 1e-6);

    std::optional<ScoreSpan> dense = ScoreSpan(ScoreTerm{.scores = scores});
    EXPECT_DOUBLE_EQ(lookupScore(dense, accessor, TransitionType::LABEL_TO_LABEL, 0), 7.0, 1e-6);
    EXPECT_DOUBLE_EQ(lookupScore(dense, accessor, TransitionType::LABEL_TO_LABEL, 1), 101.0, 1e-6);

    EXPECT_DOUBLE_EQ(lookupScore(std::nullopt, accessor, TransitionType::LABEL_TO_LABEL, 0), 100.0, 1e-6);
}

}  // namespace Nn
