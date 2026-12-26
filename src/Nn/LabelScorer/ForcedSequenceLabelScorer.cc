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
#include "ForcedSequenceLabelScorer.hh"

#include <algorithm>
#include <limits>

#include <Tokenizer/AbstractTokenizer.hh>
#include <Tokenizer/Module.hh>

#include "ScoringContext.hh"

namespace Nn {

namespace {

// Whether the transition emits a label, i.e. advances in the target sequence
bool emitsLabel(TransitionType transitionType) {
    switch (transitionType) {
        case TransitionType::LABEL_TO_LABEL:
        case TransitionType::BLANK_TO_LABEL:
        case TransitionType::SILENCE_TO_LABEL:
        case TransitionType::NONWORD_TO_LABEL:
        case TransitionType::INITIAL_LABEL:
            return true;
        default:
            return false;
    }
}

}  // namespace

ForcedSequenceScoreAccessor::ForcedSequenceScoreAccessor(std::shared_ptr<std::vector<LabelIndex> const> targetSequence, size_t position, Score infinityScore)
        : targetSequence_(std::move(targetSequence)),
          position_(position),
          infinityScore_(infinityScore) {}

Score ForcedSequenceScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    if (transitionType == TransitionType::SENTENCE_END) {
        return position_ == targetSequence_->size() ? 0.0 : infinityScore_;
    }
    if (emitsLabel(transitionType)) {
        return (position_ < targetSequence_->size() and (*targetSequence_)[position_] == labelIndex) ? 0.0 : infinityScore_;
    }
    return 0.0;
}

std::optional<ScoreSpan> ForcedSequenceScoreAccessor::getScores() const {
    static constexpr Score zeroScore = 0.0;
    size_t                 start     = std::min(position_, targetSequence_->size());
    size_t                 numLabels = start < targetSequence_->size() ? 1ul : 0ul;
    return ScoreSpan(std::span<LabelIndex const>(targetSequence_->data() + start, numLabels),
                     ScoreTerm{.scores = std::span<Score const>(&zeroScore, numLabels)});
}

const Core::ParameterFloat ForcedSequenceLabelScorer::paramInfinityScore(
        "infinity-score",
        "Score of labels that deviate from the target sequence (and of a sentence end before its end). The default, the "
        "maximal score value, counts as infinite, independent of the `scale` of the label scorer. A finite value only allows "
        "deviating labels if the label scorer is not the first stage of a lexicon-free time- or label-synchronous search, "
        "which only considers the next target label.",
        Core::Type<Score>::max);

ForcedSequenceLabelScorer::ForcedSequenceLabelScorer(Core::Configuration const& config)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::ALL),
          infinityScore_(paramInfinityScore(config)),
          targetSequence_(),
          tokenizer_() {
    if (infinityScore_ >= Core::Type<Score>::max) {
        // Unlike the maximal score value, infinity stays infinite if it is scaled
        infinityScore_ = std::numeric_limits<Score>::infinity();
    }

    // The tokenizer is optional: without it, the target sequence can only be set as label indices
    auto const& tokenizerFactory = Tokenizer::Module::instance().tokenizerFactory();
    auto        tokenizerConfig  = select("tokenizer");
    if (not tokenizerFactory.paramTokenizerType(tokenizerConfig).empty()) {
        auto created = tokenizerFactory.createTokenizer(tokenizerConfig);
        if (not created) {
            criticalError("Failed to create the tokenizer: %s", created.error().message().c_str());
        }
        else {
            tokenizer_ = std::move(*created);
        }
    }
}

void ForcedSequenceLabelScorer::setTargetSequence(std::vector<LabelIndex> const& targetSequence) {
    targetSequence_ = std::make_shared<std::vector<LabelIndex> const>(targetSequence);
}

Core::Status ForcedSequenceLabelScorer::setTargetText(std::string const& text) {
    if (not tokenizer_) {
        return Core::Status(Core::StatusCode::FailedPrecondition, "No tokenizer configured, set `tokenizer.type` to set the target sequence from a text");
    }
    auto ids = TRY(tokenizer_->encode(text));
    setTargetSequence(std::vector<LabelIndex>(ids.begin(), ids.end()));
    return Core::Status();
}

Core::Expected<ScoringContextRef> ForcedSequenceLabelScorer::getInitialScoringContext() {
    return Core::ref(new StepScoringContext());
}

Core::Expected<ScoringContextRef> ForcedSequenceLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    if (not emitsLabel(transitionType)) {
        return scoringContext;
    }
    StepScoringContextRef stepScoringContext(dynamic_cast<StepScoringContext const*>(scoringContext.get()));
    return Core::ref(new StepScoringContext(stepScoringContext->currentStep + 1));
}

Core::Expected<std::optional<ScoreAccessorRef>> ForcedSequenceLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    if (not targetSequence_) {
        return std::unexpected(Core::Status(Core::StatusCode::FailedPrecondition, "No target sequence set, call `setTargetSequence` before scoring"));
    }
    StepScoringContextRef stepScoringContext(dynamic_cast<StepScoringContext const*>(scoringContext.get()));
    return Core::ref(new ForcedSequenceScoreAccessor(targetSequence_, stepScoringContext->currentStep, infinityScore_));
}

}  // namespace Nn
