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

#include "ScoreAccessor.hh"

#include <Core/Types.hh>
#include <Math/Utilities.hh>

#include "Types.hh"

namespace Nn {

/*
 * ===================
 * ==== ScoreSpan ====
 * ===================
 */

std::optional<ScoreSpan> ScoreSpan::sum(std::vector<ScoreSpan> const& views, std::vector<LabelIndex>& labelStorage, std::vector<Score>& scoreStorage) {
    if (views.empty()) {
        return std::nullopt;
    }

    // The shortest sparse view, if any
    ScoreSpan const* shortest = nullptr;
    for (auto const& view : views) {
        if (view.labels_ and (shortest == nullptr or view.size() < shortest->size())) {
            shortest = &view;
        }
    }

    if (shortest == nullptr) {
        // All dense: concatenate the terms if they cover the same labels
        ScoreSpan result(views.front());
        for (size_t i = 1ul; i < views.size(); ++i) {
            if (not result.addTerms(views[i])) {
                return std::nullopt;
            }
        }
        return result;
    }

    // Sparse: the labels of the shortest sparse view that all other views cover, with their summed scores.
    // The labels of the shortest view are ascending, so the result's are too.
    labelStorage.clear();
    scoreStorage.clear();
    labelStorage.reserve(shortest->size());
    scoreStorage.reserve(shortest->size());
    shortest->forEach([&](LabelIndex label, Score score) {
        for (auto const& view : views) {
            if (&view == shortest) {
                continue;
            }
            auto viewScore = view.score(label);
            if (not viewScore) {
                return;
            }
            score += *viewScore;
        }
        if (Math::isinf(score) or score >= Core::Type<Score>::max) {
            return;
        }
        labelStorage.push_back(label);
        scoreStorage.push_back(score);
    });
    return ScoreSpan(std::span<LabelIndex const>(labelStorage), ScoreTerm{.scores = scoreStorage});
}

/*
 * =======================
 * ==== ScoreAccessor ====
 * =======================
 */

Score ScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    return 0.0;
}

std::optional<ScoreSpan> ScoreAccessor::getScores() const {
    return std::nullopt;
}

TimeframeIndex ScoreAccessor::getTime() const {
    return 0;
}

/*
 * =============================
 * ==== VectorScoreAccessor ====
 * =============================
 */

VectorScoreAccessor::VectorScoreAccessor(std::shared_ptr<std::vector<Score>> scores, TimeframeIndex time)
        : scores_(scores),
          time_(time) {}

Score VectorScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    return scores_->at(labelIndex);
}

std::optional<ScoreSpan> VectorScoreAccessor::getScores() const {
    return ScoreSpan(ScoreTerm{.scores = std::span<Score const>(*scores_)});
}

TimeframeIndex VectorScoreAccessor::getTime() const {
    return time_;
}

/*
 * =============================
 * === DataViewScoreAccessor ===
 * =============================
 */

DataViewScoreAccessor::DataViewScoreAccessor(DataView const& dataView, TimeframeIndex time)
        : dataView_(dataView),
          time_(time) {}

Score DataViewScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    return dataView_[labelIndex];
}

std::optional<ScoreSpan> DataViewScoreAccessor::getScores() const {
    return ScoreSpan(ScoreTerm{.scores = std::span<Score const>(dataView_.data(), dataView_.size())});
}

TimeframeIndex DataViewScoreAccessor::getTime() const {
    return time_;
}

}  // namespace Nn
