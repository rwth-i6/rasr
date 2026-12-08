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

#ifndef SCORE_ACCESSOR_HH
#define SCORE_ACCESSOR_HH

#include <algorithm>
#include <optional>
#include <span>
#include <vector>

#include <Core/ReferenceCounting.hh>
#include "DataView.hh"
#include "TransitionTypes.hh"
#include "Types.hh"

namespace Nn {

struct ScoreTerm {
    std::span<Score const> scores;
    Score                  scale = 1.0;
};

/*
 * View of the scores of an accessor, as the weighted sum of one or more score spans of the same length.
 *
 * Dense (`labels` not set): position `i` holds the score of label `i`. Labels beyond `size()` are not covered by the
 * view: they are scored via `ScoreAccessor::getScore` and can still follow.
 *
 * Sparse (`labels` set): position `i` holds the score of label `(*labels)[i]`; the labels are sorted ascending. Only
 * the listed labels can follow via a transition that emits a new label; all other labels are impossible for such
 * transitions. Like dense scores, the listed scores don't depend on the type of the transition. Transitions without a
 * new label (blank, silence, label loop) and the sentence end are always candidates if they are not listed, and are
 * scored via `ScoreAccessor::getScore`, which must return an infinite score for unlisted labels emitted by a
 * transition.
 */
struct ScoreSpan {
    std::vector<ScoreTerm>                     terms;
    std::optional<std::span<LabelIndex const>> labels;

    ScoreSpan(std::vector<ScoreTerm>&& terms, std::optional<std::span<LabelIndex const>> labels = std::nullopt)
            : terms(std::move(terms)), labels(labels) {
        if (not this->terms.empty()) {
            // All terms must have score spans of the same length
            size_t commonSize = this->terms.front().scores.size();
            require(std::all_of(this->terms.begin(), this->terms.end(), [commonSize](auto const& term) {
                return term.scores.size() == commonSize;
            }));
        }
        require(not this->labels or this->labels->size() == size());
    }

    ScoreSpan(ScoreTerm&& term, std::optional<std::span<LabelIndex const>> labels = std::nullopt)
            : ScoreSpan(std::vector<ScoreTerm>{std::move(term)}, labels) {}

    bool isSparse() const {
        return labels.has_value();
    }

    // Number of positions, i.e. the length of the score spans in the terms
    size_t size() const {
        return terms.empty() ? 0ul : terms.front().scores.size();
    }

    // Label at a given position
    LabelIndex label(size_t pos) const {
        return labels ? (*labels)[pos] : static_cast<LabelIndex>(pos);
    }

    // Score at a given position, the weighted sum over all terms
    Score operator[](size_t pos) const {
        // Fast path without loop for common 1-element case
        if (terms.size() == 1ul) {
            return terms.front().scores[pos] * terms.front().scale;
        }

        Score result = 0.0;
        for (auto const& term : terms) {
            result += term.scores[pos] * term.scale;
        }
        return result;
    }

    // Position of a label, if the view covers it
    std::optional<size_t> find(LabelIndex label) const {
        if (not labels) {
            return label < size() ? std::optional<size_t>(label) : std::nullopt;
        }
        auto it = std::lower_bound(labels->begin(), labels->end(), label);
        if (it == labels->end() or *it != label) {
            return std::nullopt;
        }
        return static_cast<size_t>(it - labels->begin());
    }
};

/*
 * Abstract base class for score accessor interface
 */
class ScoreAccessor : public Core::ReferenceCounted {
public:
    virtual Score getScore(TransitionType transitionType, LabelIndex labelIndex = invalidLabelIndex) const;

    // Optional view of the scores, see `ScoreSpan`. A dense view lets the searches read contiguous scores, a sparse view
    // limits the labels that can follow.
    virtual std::optional<ScoreSpan> getScores() const;

    virtual TimeframeIndex getTime() const;

    virtual ~ScoreAccessor() = default;
};

typedef Core::Ref<ScoreAccessor> ScoreAccessorRef;

// Score of a label from the score view if it covers the label, otherwise via `ScoreAccessor::getScore`
inline Score lookupScore(std::optional<ScoreSpan> const& scoreSpan, ScoreAccessorRef const& scoreAccessor, TransitionType transitionType, LabelIndex label) {
    if (scoreSpan) {
        if (auto pos = scoreSpan->find(label)) {
            return (*scoreSpan)[*pos];
        }
    }
    return scoreAccessor->getScore(transitionType, label);
}

/*
 * Score accessor that contains a vector of scores for each label
 */
class VectorScoreAccessor : public ScoreAccessor {
public:
    VectorScoreAccessor(std::shared_ptr<std::vector<Score>> scores, TimeframeIndex time);

    Score                    getScore(TransitionType transitionType, LabelIndex labelIndex = invalidLabelIndex) const override;
    std::optional<ScoreSpan> getScores() const override;
    TimeframeIndex           getTime() const override;

private:
    std::shared_ptr<std::vector<Score>> scores_;
    TimeframeIndex                      time_;
};

/*
 * Score accessor that contains a DataView of scores
 */
class DataViewScoreAccessor : public ScoreAccessor {
public:
    DataViewScoreAccessor(DataView const& dataView, TimeframeIndex time);

    Score                    getScore(TransitionType transitionType, LabelIndex labelIndex = invalidLabelIndex) const override;
    std::optional<ScoreSpan> getScores() const override;
    TimeframeIndex           getTime() const override;

private:
    DataView       dataView_;
    TimeframeIndex time_;
};

}  // namespace Nn

#endif  // SCORE_ACCESSOR_HH
