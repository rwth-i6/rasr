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

#ifndef ENCODER_HH
#define ENCODER_HH

#include <deque>
#include <optional>

#include <Core/Channel.hh>
#include <Core/Component.hh>
#include <Core/Expected.hh>
#include <Core/StopWatch.hh>

#include "DataView.hh"

namespace Nn {

/**
 * This struct represents one output frame of the encoder and the input frames that correspond to it, counted from the last time reset was called.
 * The boundaries are inclusive for input_start and exclusive for input_end.
 */
struct EncodedSpan {
    DataView encoding;
    size_t   input_start;
    size_t   input_end;
};

/**
 * Encoder class can take features (e.g. from feature flow) and run them through an encoder model to get encoder states.
 * Works with input/output buffer logic, i.e. features get added to an input buffer and outputs are retreived from an output buffer.
 */
class Encoder : public virtual Core::Component,
                public Core::ReferenceCounted {
public:
    Encoder(Core::Configuration const& config);
    virtual ~Encoder() = default;

    // Prepares the Encoder to receive new inputs.
    // Clears the accumulated timing and statistics and delegates to `resetInternal`.
    void reset();

    // Log the timing and statistics accumulated since the last `reset` or `resetStatistics`.
    virtual void logStatistics() const;

    // Clears the accumulated timing and statistics without affecting the buffers
    void resetStatistics();

    // Add the statistics of another encoder of the same type, e.g. the encoder of another segment
    virtual void addStatistics(Encoder const& other);

    // Signal that no more features are expected for the current segment.
    void signalNoMoreFeatures();

    // Add a single input feature
    virtual void addInput(DataView const& input);

    // Add input features for multiple time steps at once
    virtual void addInputs(DataView const& inputs, size_t nTimesteps);

    // Retrieve the next encoder output frame
    // Performs encoder forwarding internally if necessary
    // None if not enough input features are available yet
    Core::Expected<std::optional<EncodedSpan>> getNextOutput();

protected:
    std::deque<DataView>    inputBuffer_;
    std::deque<EncodedSpan> outputBuffer_;

    bool expectMoreFeatures_;

    Core::StopWatch encodeTime_;

    // Total number of input features (T) handed to this encoder in the current segment
    size_t numInputFeatures_ = 0ul;

    // Channel that `logStatistics` writes to. Disabled unless a target is configured.
    mutable Core::XmlChannel statisticsChannel_;

    // Clear the state that belongs to the concrete Encoder, e.g. input buffers and segment-end
    // flags. `reset` handles the statistics, so implementations must not touch them.
    virtual void resetInternal();

    // Clear the timers and statistics of the concrete Encoder. Called by `reset` and `resetStatistics`.
    virtual void resetStatisticsInternal() {}

    // Encode features inside the input buffer and put the results into the output buffer
    virtual Core::Status encode() = 0;

    // Clean up all features from input buffer that have been processed by `encode` and are not needed anymore.
    // By default, this clears out the entire input buffer.
    virtual void postEncodeCleanup();

    // Check if encoder is ready to encode.
    // By default, allow encoding only after segment end has been signaled.
    virtual bool canEncode() const;

    // Hook for subclasses to break down `encode-time`. Called inside that element, so only
    // timers whose intervals are contained in it belong here.
    virtual void logEncodeBreakdown() const {}

    // Hook for subclasses to add statistics that are not part of `encode-time`.
    virtual void logAdditionalStatistics() const {}
};

}  // namespace Nn

#endif  // ENCODER_HH
