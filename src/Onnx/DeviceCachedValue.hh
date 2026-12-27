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

#include <Core/Expected.hh>
#include <Core/Status.hh>

#include "Device.hh"
#include "Value.hh"

namespace Onnx {

/*
 * Input tensor that is passed unchanged to many session runs, e.g. the encoder states in every step of an attention decoder.
 * The tensor is stored once and each run gets a non-owning view of it, so it is not copied on the host per run.
 * For sessions on a device (e.g. CUDA), the tensor is additionally copied to that device once (at the first run that
 * needs it) and the view refers to the device memory, so onnxruntime doesn't copy it to the device in every run either.
 */
class DeviceCachedValue {
public:
    DeviceCachedValue();
    ~DeviceCachedValue();

    DeviceCachedValue(DeviceCachedValue const&)            = delete;
    DeviceCachedValue& operator=(DeviceCachedValue const&) = delete;

    bool empty() const;

    // Replace the tensor by `value`, which must be in host memory
    void set(Value&& value);

    // Remove the tensor, the device memory stays allocated for the next one
    void clear();

    /*
     * Non-owning view as input for a session run on the given device (`Session::deviceType()` and `Session::deviceIndex()`),
     * valid until the next `set` or `clear`. For CPU this is the host tensor itself.
     * One device copy is kept: views alternating between different devices copy the tensor every time.
     * Fails if the copy to the device fails, e.g. when the device is out of memory.
     */
    Core::Expected<Value> view(DeviceType deviceType, int deviceIndex = 0);

private:
    Value      host_;
    void*      device_;          // copy of `host_` in device memory, if `uploaded_`
    size_t     deviceCapacity_;  // in bytes
    DeviceType deviceType_;      // device of `device_`
    int        deviceIndex_;
    bool       uploaded_;

    Core::Status upload(DeviceType deviceType, int deviceIndex);
};

}  // namespace Onnx

#endif  // _ONNX_DEVICE_CACHED_VALUE_HH
