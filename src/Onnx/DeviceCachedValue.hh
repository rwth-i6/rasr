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
#ifndef _ONNX_DEVICE_CACHED_VALUE_HH
#define _ONNX_DEVICE_CACHED_VALUE_HH

#include <vector>

#include <Core/Expected.hh>
#include <Core/Status.hh>
#include <Nn/LabelScorer/DataView.hh>

#include "Device.hh"
#include "Session.hh"
#include "Value.hh"

namespace Onnx {

/*
 * Input tensor that is passed unchanged to many session runs, e.g. the encoder states in every step of an attention decoder.
 * The tensor consists of the given frames. It is put together once in the memory of the device that the session computes
 * on, at the first run that needs it, and each run gets a non-owning view of it, so it is not copied per run.
 * Frames that are already on that device are copied within the device, without going through host memory.
 */
class DeviceCachedValue {
public:
    DeviceCachedValue();
    ~DeviceCachedValue();

    DeviceCachedValue(DeviceCachedValue const&)            = delete;
    DeviceCachedValue& operator=(DeviceCachedValue const&) = delete;

    bool empty() const;

    // Replace the tensor by one of shape [1, T, F] that consists of T >= 1 frames of size F
    // Each frame can be in host or device memory. Fails if the frames have different sizes.
    Core::Status set(std::vector<Nn::DataView>&& frames);

    // Remove the tensor and release the frames, the device memory stays allocated for the next one
    void clear();

    /*
     * Non-owning view as input for a run of the given session, valid until the next `set` or `clear`.
     * One device copy is kept: views alternating between different devices copy the tensor every time.
     * Fails if the copy to the device fails, e.g. when the device is out of memory.
     */
    Core::Expected<Value> view(Session const& session);

private:
    std::vector<Nn::DataView> frames_;

    Value      host_;            // tensor in host memory, empty until it is needed there
    void*      device_;          // tensor in device memory, if `uploaded_`
    size_t     deviceCapacity_;  // in bytes
    DeviceType deviceType_;      // device of `device_`
    int        deviceIndex_;
    bool       uploaded_;

    std::vector<int64_t> shape() const;

    Core::Status setupHost();
    Core::Status upload(DeviceType deviceType, int deviceIndex);
};

// Input of shape [1, F] for a run of the given session, without a copy if `frame` is on the session's device
// `frame` must stay alive during the run
Core::Expected<Value> singleFrameInput(Nn::DataView const& frame, Session const& session);

}  // namespace Onnx

#endif  // _ONNX_DEVICE_CACHED_VALUE_HH
