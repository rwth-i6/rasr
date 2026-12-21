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
#include "DeviceCachedValue.hh"

#include <Core/Assertions.hh>

namespace Onnx {

DeviceCachedValue::DeviceCachedValue()
        : host_(),
          device_(nullptr),
          deviceCapacity_(0ul),
          deviceType_(DeviceType::CPU),
          deviceIndex_(0),
          uploaded_(false) {
}

DeviceCachedValue::~DeviceCachedValue() {
    freeDeviceMemory(deviceType_, device_);
}

bool DeviceCachedValue::empty() const {
    return host_.empty();
}

void DeviceCachedValue::set(Value&& value) {
    require(not value.isOnDevice());
    host_     = std::move(value);
    uploaded_ = false;
}

void DeviceCachedValue::clear() {
    host_     = Value();
    uploaded_ = false;
}

Core::Expected<Value> DeviceCachedValue::view(DeviceType deviceType, int deviceIndex) {
    require(not empty());
    if (deviceType == DeviceType::CPU) {
        return host_.view();
    }
    if (not uploaded_ or deviceType != deviceType_ or deviceIndex != deviceIndex_) {
        TRY(upload(deviceType, deviceIndex));
    }
    auto info  = host_.value_.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    return Value(Ort::Value::CreateTensor(deviceMemoryInfo(deviceType_, deviceIndex_), device_, host_.value_.GetTensorSizeInBytes(),
                                          shape.data(), shape.size(), info.GetElementType()));
}

Core::Status DeviceCachedValue::upload(DeviceType deviceType, int deviceIndex) {
    size_t bytes = host_.value_.GetTensorSizeInBytes();
    require_gt(bytes, 0ul);
    uploaded_ = false;  // until the copy below succeeded
    if (bytes > deviceCapacity_ or deviceType != deviceType_ or deviceIndex != deviceIndex_) {
        // Waits for pending work on the old memory
        freeDeviceMemory(deviceType_, device_);
        device_         = nullptr;
        deviceCapacity_ = 0ul;
        deviceType_     = deviceType;
        deviceIndex_    = deviceIndex;
        device_         = TRY(allocateDeviceMemory(deviceType_, deviceIndex_, bytes));
        deviceCapacity_ = bytes;
    }
    // Synchronous: runs that read the old data have finished (session runs synchronize their outputs), and the host
    // tensor may be released or changed right afterwards
    TRY(copyHostToDevice(deviceType_, device_, host_.value_.GetTensorRawData(), bytes));
    uploaded_ = true;
    return Core::Status();
}

}  // namespace Onnx
