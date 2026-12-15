#include "PriorLabelScorer.hh"

#include <span>
#include <vector>

#include "ScoreAccessor.hh"
#include "ScoringContext.hh"
#include "TransitionTypes.hh"

namespace {

/*
 * Score accessor over the input scores of one step, optionally negated, plus the scaled prior
 */
class PriorScoreAccessor : public Nn::ScoreAccessor {
public:
    using Score = Nn::Score;

    PriorScoreAccessor(Nn::DataView const& input, Nn::TimeframeIndex time, bool negateInput, std::shared_ptr<Nn::Prior<Score>> prior)
            : input_(input), time_(time), negateInput_(negateInput), prior_(prior) {}

    virtual Score getScore(Nn::TransitionType transitionType, Nn::LabelIndex labelIndex = Nn::invalidLabelIndex) const override {
        Score score = input_[labelIndex];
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

    // Dense: the input scores (scaled by -1 if negated) plus the scaled prior
    std::optional<Nn::ScoreSpan> getScores() const override {
        std::vector<Nn::ScoreTerm> terms{{.scores = std::span<Score const>(input_.data(), input_.size()),
                                          .scale  = negateInput_ ? Score(-1.0) : Score(1.0)}};
        if (prior_->scale() != 0.0) {
            require_eq(input_.size(), prior_->size());  // Prior size must match input vocab size
            terms.push_back({.scores = std::span<Score const>(&prior_->at(0), prior_->size()), .scale = prior_->scale()});
        }
        return Nn::ScoreSpan(std::move(terms));
    }

    virtual Nn::TimeframeIndex getTime() const override {
        return time_;
    }

private:
    Nn::DataView                      input_;
    Nn::TimeframeIndex                time_;
    const bool                        negateInput_;
    std::shared_ptr<Nn::Prior<Score>> prior_;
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
    StepScoringContextRef stepScoringContext(dynamic_cast<StepScoringContext const*>(scoringContext.get()));
    auto                  input = getInput(stepScoringContext->segment, stepScoringContext->currentStep);
    if (not input) {
        countUncomputedAccessors();
        return std::nullopt;
    }

    return Core::ref(new PriorScoreAccessor(*input, stepScoringContext->currentStep, negateInput_, prior_));
}

}  // namespace Nn
