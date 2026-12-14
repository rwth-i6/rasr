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
#include <functional>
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
 * Label-keyed view of the scores of an accessor. A view either covers every label the searches score (dense, e.g. a
 * score vector over the whole vocabulary) or only a few, sorted labels (sparse). Only the labels it covers can follow
 * via a transition that emits a new label. Transitions without a new label (blank, silence, label loop), transitions to
 * nonwords and the sentence end are also possible to uncovered labels; they are scored via `ScoreAccessor::getScore`, which must return an
 * infinite score for an uncovered label emitted by a transition. Like dense scores, the scores of a view don't depend on
 * the type of the transition.
 *
 * Internally the scores are the weighted sum of one or more score spans of the same length (terms), indexed by the
 * position of the label.
 */
class ScoreSpan {
public:
    // Dense view: the score of label `i` is the weighted sum of the `i`-th scores of the terms
    ScoreSpan(std::vector<ScoreTerm>&& terms)
            : terms_(std::move(terms)), labels_() {
        checkTerms();
    }

    ScoreSpan(ScoreTerm&& term)
            : ScoreSpan(std::vector<ScoreTerm>{std::move(term)}) {}

    // Sparse view: the score of label `labels[i]` is the weighted sum of the `i`-th scores of the terms.
    // The labels must be strictly ascending.
    ScoreSpan(std::span<LabelIndex const> labels, ScoreTerm&& term)
            : terms_{std::move(term)}, labels_(labels) {
        checkTerms();
        require_eq(labels.size(), size());
        require(std::adjacent_find(labels.begin(), labels.end(), std::greater_equal<LabelIndex>()) == labels.end());
    }

    // Score of a label, if the view covers it
    std::optional<Score> score(LabelIndex label) const {
        if (not labels_) {
            return label < size() ? std::optional<Score>(scoreAt(label)) : std::nullopt;
        }
        auto it = std::lower_bound(labels_->begin(), labels_->end(), label);
        if (it == labels_->end() or *it != label) {
            return std::nullopt;
        }
        return scoreAt(it - labels_->begin());
    }

    // Calls `visit(label, score)` for every covered label, in ascending label order
    template<typename Visitor>
    void forEach(Visitor&& visit) const {
        size_t n = size();
        if (not labels_) {
            for (size_t pos = 0ul; pos < n; ++pos) {
                visit(static_cast<LabelIndex>(pos), scoreAt(pos));
            }
        }
        else {
            for (size_t pos = 0ul; pos < n; ++pos) {
                visit((*labels_)[pos], scoreAt(pos));
            }
        }
    }

    // Multiplies all scores by `factor`
    void scale(Score factor) {
        for (auto& term : terms_) {
            term.scale *= factor;
        }
    }

    // Adds the scores of `other` label by label if both views are dense and cover the same labels.
    // Returns false and leaves this view unchanged otherwise.
    bool addTerms(ScoreSpan const& other) {
        if (labels_ or other.labels_ or size() != other.size()) {
            return false;
        }
        terms_.insert(terms_.end(), other.terms_.begin(), other.terms_.end());
        return true;
    }

    /*
     * Sum of several views, label by label: if all are dense and cover the same labels, a dense view over all their
     * terms. Otherwise, if at least one is sparse, a sparse view of the labels that all views cover with finite summed
     * score, stored in `labelStorage` and `scoreStorage`, which must outlive the result. Otherwise none.
     */
    static std::optional<ScoreSpan> sum(std::vector<ScoreSpan> const& views, std::vector<LabelIndex>& labelStorage, std::vector<Score>& scoreStorage);

private:
    std::vector<ScoreTerm>                     terms_;
    std::optional<std::span<LabelIndex const>> labels_;

    void checkTerms() const {
        // All terms must have score spans of the same length
        size_t commonSize = size();
        require(std::all_of(terms_.begin(), terms_.end(), [commonSize](auto const& term) {
            return term.scores.size() == commonSize;
        }));
    }

    // Number of covered labels
    size_t size() const {
        return terms_.empty() ? 0ul : terms_.front().scores.size();
    }

    // Weighted sum over all terms at a given position
    Score scoreAt(size_t pos) const {
        // Fast path without loop for common 1-element case
        if (terms_.size() == 1ul) {
            return terms_.front().scores[pos] * terms_.front().scale;
        }

        Score result = 0.0;
        for (auto const& term : terms_) {
            result += term.scores[pos] * term.scale;
        }
        return result;
    }
};

/*
 * Abstract base class for score accessor interface
 */
class ScoreAccessor : public Core::ReferenceCounted {
public:
    virtual Score getScore(TransitionType transitionType, LabelIndex labelIndex = invalidLabelIndex) const;

    // Optional label-keyed view of the scores, see `ScoreSpan`. It lets the searches read the scores without a virtual
    // call per label and, for a sparse view, limits the labels that can follow.
    virtual std::optional<ScoreSpan> getScores() const;

    // Input frame at which the scores were computed. Scorers that don't run over the input frames, e.g. language
    // models, return 0: the searches take the maximum over all scorers' times as the frame of a label.
    virtual TimeframeIndex getTime() const;

    virtual ~ScoreAccessor() = default;
};

typedef Core::Ref<ScoreAccessor> ScoreAccessorRef;

// Score of a label from the score view if it covers the label, otherwise via `ScoreAccessor::getScore`
inline Score lookupScore(std::optional<ScoreSpan> const& scoreSpan, ScoreAccessorRef const& scoreAccessor, TransitionType transitionType, LabelIndex label) {
    if (scoreSpan) {
        if (auto score = scoreSpan->score(label)) {
            return *score;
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
