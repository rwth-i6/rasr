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

#ifndef ONNX_ENCODER_HH
#define ONNX_ENCODER_HH

#include <map>

#include <Nn/LabelScorer/Encoder.hh>
#include <Nn/LabelScorer/EncoderFactory.hh>

#include "DeviceCachedValue.hh"
#include "Model.hh"
#include "StateManager.hh"

namespace Onnx {

// Encoder that runs the input features through an ONNX model
class OnnxEncoder : public Nn::Encoder {
public:
    using Precursor = Nn::Encoder;

    static const Core::ParameterInt paramInputsPerOutput;
    static const Core::ParameterInt paramInputStepSize;

    OnnxEncoder(Core::Configuration const& config, Nn::ModelCache& modelCache);
    virtual ~OnnxEncoder() = default;

protected:
    struct SessionRunResult {
        Nn::DataView outputView;
        size_t       nOutputs;
        size_t       outputSize;
    };

    const size_t inputsPerOutput_;
    const size_t inputStepSize_;

    std::shared_ptr<Model> onnxModel_;
    std::string            featuresName_;
    std::string            featuresSizeName_;
    std::string            outputName_;

    DeviceCachedValue sessionFeatures_;  // Only set during a session run

    std::unique_ptr<StateManager>  stateManager_;
    std::vector<OnnxStateVariable> stateVariables_;

    Core::StopWatch onnxSessionTime_;
    // One per `encode()` for this encoder, one per chunk for `ChunkedOnnxEncoder`
    size_t numSessionRuns_ = 0ul;

    // Clear buffers, segment end flag and ONNX state variables
    void resetInternal() override;

    // Encode features inside the input buffer and put the results into the output buffer
    virtual Core::Status encode() override;

    // Runs onnxModel_ on features from inputBuffer_[inputStartIndex : inputStartIndex + nInputs]
    // Potentially add zero-padding features to inputs before running session
    Core::Expected<SessionRunResult> runSession(size_t inputStartIndex, size_t nInputs, size_t leftZeroPadding = 0ul, size_t rightZeroPadding = 0ul);

    // Whether the outputs of a session on a device are needed in host memory, otherwise they stay on the device
    virtual bool needsOutputsOnHost() const;

    void logEncodeBreakdown() const override;
    void logAdditionalStatistics() const override;
};

/*
 * Encoder that chunks the input features before running them through an ONNX model
 * For example with chunk-size = 50, step-size = 25, left-padding = 10, right-padding = 5
 * and 90 feature inputs in total
 *  - The first chunk consists of features 0 to 55 and the outputs corresponding to
 *    features 0 to 50 are returned
 *  - The second chunk consists of features 15 to 80 and the outputs corresponding to
 *    features 25 to 75 are returned
 *  - The third chunk consists of features 40 to 90 and the outputs corresponding to
 *    features 50 to 90 are returned
 * The center of chunk i ends at first-chunk-size + i * step-size and spans chunk-size features, clipped at the segment
 * start. A first-chunk-size smaller than chunk-size lets a stateful encoder run its first chunk as soon as its first
 * outputs are final, and all later chunks right when their last outputs are final.
 * The last chunk of a segment also returns the outputs past the segment end, which an encoder computes from its internal
 * padding, unless zero-padding was appended. This needs the segment end to be signaled before the last chunk runs, so
 * these outputs are lost if the segment ends exactly at the end of a chunk center, with right-padding 0 and
 * step-size >= chunk-size.
 * A stateful encoder whose sessions overlap (left-padding, right-padding or step-size < chunk-size) needs a state
 * manager that drops the overlapping part from the state, e.g. `discard-suffix-length` of the conformer state manager.
 */
class ChunkedOnnxEncoder : public OnnxEncoder {
public:
    using Precursor = OnnxEncoder;

    static const Core::ParameterInt    paramChunkSize;
    static const Core::ParameterInt    paramStepSize;
    static const Core::ParameterInt    paramLeftPadding;
    static const Core::ParameterInt    paramRightPadding;
    static const Core::ParameterBool   paramZeroPadding;
    static const Core::ParameterInt    paramFirstChunkSize;
    static const Core::Choice          windowTypeChoice;
    static const Core::ParameterChoice paramWindowType;
    static const Core::Choice          interpolationModeChoice;
    static const Core::ParameterChoice paramInterpolationMode;

    ChunkedOnnxEncoder(Core::Configuration const& config, Nn::ModelCache& modelCache);

protected:
    void resetInternal() override;

    // Check if enough features are buffered to fill the chunk or segment end has been signaled
    virtual bool canEncode() const override;

    // Encode a single chunk of features
    virtual Core::Status encode() override;

    // Interpolation runs in host memory
    virtual bool needsOutputsOnHost() const override;

    // Discard all features from input buffer that are no longer needed for future chunks
    virtual void postEncodeCleanup() override;

private:
    enum WindowType {
        None,
        Triangular,
        Hamming,
    };

    enum InterpolationMode {
        NoInterpolation,
        Linear,
        LogLinear,
        NegLogLinear,
    };

    struct PendingOutput {
        size_t                 inputEnd;
        std::shared_ptr<f32[]> accumulator;  // Used to build up the interpolation result
        size_t                 accumulatorSize;
        f32                    totalWeight;  // For potential renormalization

        // Optional renormalization based on total weight depending on mode
        void finalize(InterpolationMode mode);
    };

    size_t            chunkSize_;
    size_t            stepSize_;
    size_t            leftPadding_;
    size_t            rightPadding_;
    bool              zeroPadding_;
    size_t            firstChunkSize_;
    std::vector<f32>  window_;
    InterpolationMode interpolationMode_;

    size_t                          chunkCenterEnd_;  // Current absolute chunk end position disregarding discarded features and the segment end
    size_t                          numDiscardedFeatures_;
    std::map<size_t, PendingOutput> pendingOutputs_;  // Associate outputs with their input start time to interpolate outputs from different chunks. Ordered for flushing

    // Absolute start of the current chunk center, clipped at 0
    size_t chunkCenterStart() const;

    // First input feature of the session for a chunk whose center starts at `centerStart`
    size_t sessionStart(size_t centerStart) const;

    // Pre-compute window weights for expected chunk output size
    void initWindow(WindowType windowType);

    // Flush all outputs for which the input start time is before `inputStart` as no outputs from later chunks will add to them
    void flushPendingOutputsUpTo(size_t inputStart);

    // Add data from outputView to associated pending output or create a new one if none exists
    void accumulatePendingOutput(Nn::EncodedSpan data, f32 weight);
};

}  // namespace Onnx

#endif  // ONNX_ENCODER_HH
