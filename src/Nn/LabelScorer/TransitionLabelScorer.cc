/** Copyright 2025 RWTH Aachen University. All rights reserved.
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

#include "TransitionLabelScorer.hh"

#include <Nn/Module.hh>

namespace Nn {

/*
 * ==================================
 * == FixedTransitionScoreAccessor ==
 * ==================================
 */

FixedTransitionScoreAccessor::FixedTransitionScoreAccessor()
        : transitionScores_() {
    for (auto const& [stringIdentifier, enumValue] : TransitionTypeArray) {
        setScore(enumValue, 0.0);
    }
}

void FixedTransitionScoreAccessor::setScore(TransitionType transitionType, Score score) {
    transitionScores_[static_cast<size_t>(transitionType)] = score;
}

Score FixedTransitionScoreAccessor::getScore(TransitionType transitionType, LabelIndex labelIndex) const {
    return transitionScores_.at(transitionType);
}

TimeframeIndex FixedTransitionScoreAccessor::getTime() const {
    return 0;
}

/*
 * ===========================
 * == TransitionLabelScorer ==
 * ===========================
 */

TransitionLabelScorer::TransitionLabelScorer(Core::Configuration const& config)
        : Core::Component(config),
          Precursor(config, TransitionPresetType::ALL),
          transitionScoreAccessor_(new FixedTransitionScoreAccessor()) {
    // The nonword transitions default to the score of the corresponding label transition, so that nonwords are scored
    // like labels unless configured otherwise
    auto labelCounterpart = [](TransitionType transitionType) -> std::optional<TransitionType> {
        switch (transitionType) {
            case LABEL_TO_NONWORD:
            case NONWORD_TO_LABEL:
            case NONWORD_TO_NONWORD:
                return LABEL_TO_LABEL;
            case BLANK_TO_NONWORD:
                return BLANK_TO_LABEL;
            case SILENCE_TO_NONWORD:
                return SILENCE_TO_LABEL;
            case NONWORD_TO_BLANK:
                return LABEL_TO_BLANK;
            case NONWORD_TO_SILENCE:
                return LABEL_TO_SILENCE;
            case NONWORD_LOOP:
                return LABEL_LOOP;
            case INITIAL_NONWORD:
                return INITIAL_LABEL;
            default:
                return std::nullopt;
        }
    };
    // The label transitions come before the nonword transitions in `TransitionTypeArray`
    for (auto const& [stringIdentifier, enumValue] : TransitionTypeArray) {
        auto  paramName    = std::string(stringIdentifier) + "-score";
        auto  counterpart  = labelCounterpart(enumValue);
        Score defaultScore = counterpart ? transitionScoreAccessor_->getScore(*counterpart) : 0.0;
        transitionScoreAccessor_->setScore(enumValue, Core::ParameterFloat(paramName.c_str(), "", defaultScore)(config));
    }
}

Core::Status TransitionLabelScorer::signalNoMoreFeatures() {
    return Core::Status();
}

Core::Expected<ScoringContextRef> TransitionLabelScorer::getInitialScoringContext() {
    return Core::ref(new ScoringContext());
}

Core::Expected<ScoringContextRef> TransitionLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    return Core::ref(new ScoringContext());
}

Core::Status TransitionLabelScorer::addInput(DataView const& input) {
    return Core::Status();
}

void TransitionLabelScorer::resetInternal() {}

Core::Expected<std::optional<ScoreAccessorRef>> TransitionLabelScorer::computeScoreAccessor(ScoringContextRef scoringContext) {
    return transitionScoreAccessor_;
}

}  // namespace Nn
