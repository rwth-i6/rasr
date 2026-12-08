#include "PriorLabelScorer.hh"

#include <mutex>
#include <vector>

#include "ScoreAccessor.hh"
#include "ScoringContext.hh"
#include "TransitionTypes.hh"

namespace {

class PriorScoreAccessor : public Nn::ScoreAccessor {
public:
    using Score = Nn::Score;

    PriorScoreAccessor(Core::Ref<ScoreAccessor> scoreAccessor, bool negateInput, std::shared_ptr<Nn::Prior<Score>> prior)
            : scoreAccessor_(scoreAccessor), negateInput_(negateInput), prior_(prior) {}

    virtual Score getScore(Nn::TransitionType transitionType, Nn::LabelIndex labelIndex = Nn::invalidLabelIndex) const override {
        Score score = scoreAccessor_->getScore(transitionType, labelIndex);
        if (negateInput_) {
            score = -score;
        }
        if (prior_->scale() != 0.0) {
            // The Prior class returns scores in +log prob space
            // Thus add it here to the -log prob space score
            score += prior_->at(labelIndex) * prior_->scale();
        }
        return score;
    }

    std::optional<Nn::ScoreSpan> getScores() const override {
        auto scoreSpan = scoreAccessor_->getScores();
        if (not scoreSpan) {
            return std::nullopt;
        }

        if (negateInput_) {
            for (auto& term : scoreSpan->terms) {
                term.scale *= -1.0;
            }
        }

        if (prior_->scale() != 0.0) {
            std::span<Score const> priorScores;
            if (scoreSpan->isSparse()) {
                // Prior of the listed labels, gathered once per accessor
                std::call_once(sparsePriorGathered_, [&]() {
                    sparsePrior_.reserve(scoreSpan->size());
                    for (size_t pos = 0ul; pos < scoreSpan->size(); ++pos) {
                        sparsePrior_.push_back(prior_->at(scoreSpan->label(pos)));
                    }
                });
                priorScores = sparsePrior_;
            }
            else {
                require(scoreSpan->size() == prior_->size());  // Prior size must match base scorer vocab size
                priorScores = std::span<Score const>(&prior_->at(0), prior_->size());
            }
            scoreSpan->terms.push_back(Nn::ScoreTerm{.scores = priorScores, .scale = prior_->scale()});
        }

        return scoreSpan;
    }

    virtual Nn::TimeframeIndex getTime() const override {
        return scoreAccessor_->getTime();
    }

private:
    Core::Ref<ScoreAccessor>          scoreAccessor_;
    const bool                        negateInput_;
    std::shared_ptr<Nn::Prior<Score>> prior_;

    mutable std::once_flag     sparsePriorGathered_;
    mutable std::vector<Score> sparsePrior_;
};

using PriorScoreAccessorRef = Core::Ref<PriorScoreAccessor>;

}  // namespace

namespace Nn {

const Core::ParameterBool PriorLabelScorer::paramNegateInput("negate-input", "whether to negate the scores obtained from Score/DataViewMessages", false);

PriorLabelScorer::PriorLabelScorer(Core::Configuration const& config)
        : Core::Component(config),
          Precursor(config),
          negateInput_(paramNegateInput(config)),
          prior_(new Nn::Prior<Score>(config)) {
    if (prior_->scale() != 0.0) {
        prior_->read();
    }
}

Core::Expected<std::optional<ScoreAccessorRef>> PriorLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    std::optional<ScoreAccessorRef> scoreAccessor = TRY(StepwiseNoOpLabelScorer::computeScoreAccessor(scoringContext));
    if (scoreAccessor) {
        scoreAccessor = Core::ref(new PriorScoreAccessor(*scoreAccessor, negateInput_, prior_));
    }
    return scoreAccessor;
}

}  // namespace Nn
