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

#include "EncoderDecoderLabelScorer.hh"

namespace Nn {

EncoderDecoderLabelScorer::EncoderDecoderLabelScorer(Core::Configuration const& config, Core::Ref<Encoder> const& encoder, Core::Ref<ScaledLabelScorer> const& decoder)
        : Core::Component(config),
          LabelScorer(config),
          encoder_(encoder),
          decoder_(decoder) {
    enabledTransitions_ = decoder_->enabledTransitions();
}

Core::Ref<ScaledLabelScorer> EncoderDecoderLabelScorer::getDecoderLabelScorer() const {
    return decoder_;
}

void EncoderDecoderLabelScorer::logStatistics() const {
    encoder_->logStatistics();
    decoder_->logStatistics();
}

Core::Status EncoderDecoderLabelScorer::signalNoMoreFeatures() {
    encoder_->signalNoMoreFeatures();
    // Call `passEncoderOutputsToDecoder()` before signaling segment end to the decoder since the decoder
    // is supposed to receive all available encoder outputs before this signal
    TRY(passEncoderOutputsToDecoder());
    return decoder_->signalNoMoreFeatures();
}

Core::Expected<ScoringContextRef> EncoderDecoderLabelScorer::getInitialScoringContext() {
    return decoder_->getInitialScoringContext();
}

Core::Expected<ScoringContextRef> EncoderDecoderLabelScorer::extendedScoringContext(ScoringContextRef scoringContext, LabelIndex nextToken, TransitionType transitionType) {
    return decoder_->extendedScoringContext(scoringContext, nextToken, transitionType);
}

void EncoderDecoderLabelScorer::cleanupCaches(Core::CollapsedVector<ScoringContextRef> const& activeContexts) {
    decoder_->cleanupCaches(activeContexts);
}

Core::Status EncoderDecoderLabelScorer::addInput(DataView const& input) {
    encoder_->addInput(input);
    return passEncoderOutputsToDecoder();
}

Core::Status EncoderDecoderLabelScorer::addInputs(DataView const& input, size_t nTimesteps) {
    encoder_->addInputs(input, nTimesteps);
    return passEncoderOutputsToDecoder();
}

void EncoderDecoderLabelScorer::reset() {
    encoder_->reset();
    decoder_->reset();
}

Core::Expected<std::optional<ScoreAccessorRef>> EncoderDecoderLabelScorer::getScoreAccessor(ScoringContextRef scoringContext) {
    return decoder_->getScoreAccessor(scoringContext);
}

Core::Expected<std::vector<std::optional<ScoreAccessorRef>>> EncoderDecoderLabelScorer::getScoreAccessors(std::vector<ScoringContextRef> const& scoringContexts) {
    return decoder_->getScoreAccessors(scoringContexts);
}

Core::Status EncoderDecoderLabelScorer::passEncoderOutputsToDecoder() {
    while (true) {
        std::optional<EncodedSpan> encoderOutput = TRY(encoder_->getNextOutput());
        if (not encoderOutput) {
            return Core::Status();
        }
        TRY(decoder_->addInput(encoderOutput->encoding));
    }
}

}  // namespace Nn
