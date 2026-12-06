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

#ifndef _SIGNAL_PEAK_NORMALIZATION_HH
#define _SIGNAL_PEAK_NORMALIZATION_HH

#include <algorithm>
#include <cmath>
#include <deque>

#include <Flow/Node.hh>
#include <Flow/Vector.hh>

namespace Signal {

/**
 * Peak normalization over a whole segment: divides every sample by the maximum absolute
 * sample value of the segment, so the output peaks at 1.0. A segment of only zeros passes
 * unchanged.
 *
 * Equals RETURNN's ExtractAudioFeatures(peak_normalization=True), which models trained in
 * RETURNN often see before an in-network log-mel feature extraction.
 *
 * The node buffers the entire segment before it outputs anything, so it adds a delay of one
 * segment and is not suited for streaming.
 */
class PeakNormalizationNode : public Flow::SleeveNode {
public:
    static std::string filterName() {
        return "signal-peak-normalization";
    }

    PeakNormalizationNode(const Core::Configuration& c)
            : Core::Component(c),
              Flow::SleeveNode(c),
              flushing_(false) {}

    virtual ~PeakNormalizationNode() {}

    virtual bool configure() {
        std::shared_ptr<const Flow::Attributes> a = getInputAttributes(0);
        if (!configureDatatype(a, Flow::Vector<f32>::type())) {
            return false;
        }
        reset();
        return putOutputAttributes(0, a);
    }

    virtual bool work(Flow::PortId p) {
        if (!flushing_) {
            Flow::DataPtr<Flow::Vector<f32>> in;
            while (getData(0, in)) {
                buffer_.push_back(in);
            }
            if (in == Flow::Data::ood()) {
                // The segment is not complete yet: keep the buffer and continue at the next call.
                return putOod(p);
            }
            normalizeBuffer();
            flushing_ = true;
        }
        if (!buffer_.empty()) {
            Flow::DataPtr<Flow::Vector<f32>> out = buffer_.front();
            buffer_.pop_front();
            return putData(0, out.get());
        }
        reset();
        return putData(0, Flow::Data::eos());
    }

private:
    std::deque<Flow::DataPtr<Flow::Vector<f32>>> buffer_;
    bool                                         flushing_;

    void reset() {
        buffer_.clear();
        flushing_ = false;
    }

    void normalizeBuffer() {
        f32 peak = 0.0f;
        for (const auto& v : buffer_) {
            for (f32 x : *v) {
                peak = std::max(peak, std::abs(x));
            }
        }
        if (peak == 0.0f) {
            return;
        }
        for (auto& v : buffer_) {
            v.makePrivate();
            for (f32& x : *v) {
                x /= peak;
            }
        }
    }
};

}  // namespace Signal

#endif  // _SIGNAL_PEAK_NORMALIZATION_HH
