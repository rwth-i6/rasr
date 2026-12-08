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
#include <vector>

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

}  // namespace

TEST(Nn, ScoreSpan, DenseFindAndScore) {
    std::vector<Score> a = {1.0, 2.0, 3.0};
    std::vector<Score> b = {10.0, 20.0, 30.0};
    ScoreSpan          span(std::vector<ScoreTerm>{{.scores = a}, {.scores = b, .scale = 0.5}});

    EXPECT_FALSE(span.isSparse());
    EXPECT_EQ(span.size(), 3ul);
    EXPECT_EQ(span.label(2), static_cast<LabelIndex>(2));
    EXPECT_DOUBLE_EQ(span[1], 12.0, 1e-6);
    EXPECT_EQ(*span.find(2), 2ul);
    EXPECT_FALSE(span.find(3).has_value());
}

TEST(Nn, ScoreSpan, SparseFindAndScore) {
    std::vector<LabelIndex> labels = {2, 5, 9};
    std::vector<Score>      scores = {0.5, 1.5, 2.5};
    ScoreSpan               span(ScoreTerm{.scores = scores, .scale = 2.0}, std::span<LabelIndex const>(labels));

    EXPECT_TRUE(span.isSparse());
    EXPECT_EQ(span.size(), 3ul);
    EXPECT_EQ(span.label(1), static_cast<LabelIndex>(5));
    EXPECT_DOUBLE_EQ(span[1], 3.0, 1e-6);
    EXPECT_EQ(*span.find(9), 2ul);
    EXPECT_FALSE(span.find(0).has_value());
    EXPECT_FALSE(span.find(6).has_value());
    EXPECT_FALSE(span.find(10).has_value());
}

TEST(Nn, ScoreSpan, EmptySparse) {
    std::vector<LabelIndex> labels;
    std::vector<Score>      scores;
    ScoreSpan               span(ScoreTerm{.scores = scores}, std::span<LabelIndex const>(labels));

    EXPECT_TRUE(span.isSparse());
    EXPECT_EQ(span.size(), 0ul);
    EXPECT_FALSE(span.find(0).has_value());
}

TEST(Nn, ScoreSpan, LookupScoreFallsBackToGetScore) {
    ScoreAccessorRef        accessor(new FallbackScoreAccessor());
    std::vector<LabelIndex> labels = {4};
    std::vector<Score>      scores = {7.0};

    std::optional<ScoreSpan> sparse = ScoreSpan(ScoreTerm{.scores = scores}, std::span<LabelIndex const>(labels));
    EXPECT_DOUBLE_EQ(lookupScore(sparse, accessor, TransitionType::LABEL_TO_LABEL, 4), 7.0, 1e-6);
    EXPECT_DOUBLE_EQ(lookupScore(sparse, accessor, TransitionType::BLANK_LOOP, 3), 103.0, 1e-6);

    std::optional<ScoreSpan> dense = ScoreSpan(ScoreTerm{.scores = scores});
    EXPECT_DOUBLE_EQ(lookupScore(dense, accessor, TransitionType::LABEL_TO_LABEL, 0), 7.0, 1e-6);
    EXPECT_DOUBLE_EQ(lookupScore(dense, accessor, TransitionType::LABEL_TO_LABEL, 1), 101.0, 1e-6);

    EXPECT_DOUBLE_EQ(lookupScore(std::nullopt, accessor, TransitionType::LABEL_TO_LABEL, 0), 100.0, 1e-6);
}

}  // namespace Nn
