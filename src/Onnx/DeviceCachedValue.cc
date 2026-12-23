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

#include <algorithm>

#include <Core/Assertions.hh>

namespace Onnx {

DeviceCachedValue::DeviceCachedValue()
        : frames_(),
          host_(),
          device_(nullptr),
          deviceCapacity_(0ul),
          deviceType_(DeviceType::CPU),
          deviceIndex_(0),
          uploaded_(false) {
}

DeviceCachedValue::~DeviceCachedValue() {
    Nn::freeDeviceMemory(deviceType_, device_);
}

bool DeviceCachedValue::empty() const {
    return frames_.empty();
}

Core::Status DeviceCachedValue::set(std::vector<Nn::DataView>&& frames) {
    verify(not frames.empty());
    clear();
    size_t featureSize = frames.front().size();
    for (auto const& frame : frames) {
        if (frame.size() != featureSize or featureSize == 0ul) {
            return Core::Status(Core::StatusCode::InvalidArgument, "Onnx: frames must have the same non-zero size, but got sizes " + std::to_string(featureSize) + " and " + std::to_string(frame.size()));
        }
    }
    frames_ = std::move(frames);
    return Core::Status();
}

void DeviceCachedValue::clear() {
    frames_.clear();
    host_     = Value();
    uploaded_ = false;
}

Core::Expected<Value> DeviceCachedValue::view(Session const& session) {
    verify(not empty());
    if (session.deviceType() == DeviceType::CPU) {
        TRY(setupHost());
        return host_.view();
    }
    if (not uploaded_ or session.deviceType() != deviceType_ or session.deviceIndex() != deviceIndex_) {
        TRY(upload(session.deviceType(), session.deviceIndex()));
    }
    return Value::wrapDeviceMemory(static_cast<f32*>(device_), shape(), deviceType_, deviceIndex_);
}

std::vector<int64_t> DeviceCachedValue::shape() const {
    return {1l, static_cast<int64_t>(frames_.size()), static_cast<int64_t>(frames_.front().size())};
}

Core::Status DeviceCachedValue::setupHost() {
    if (not host_.empty()) {
        return Core::Status();
    }
    auto host = Value::createEmpty<f32>(shape());
    for (size_t t = 0ul; t < frames_.size(); ++t) {
        Nn::DataView frame = TRY(frames_[t].toHost());
        std::copy(frame.data(), frame.data() + frame.size(), host.data<f32>(0, t));
    }
    host_ = std::move(host);
    return Core::Status();
}

Core::Status DeviceCachedValue::upload(DeviceType deviceType, int deviceIndex) {
    auto isOnTarget = [&](Nn::DataView const& frame) { return frame.isOnDevice(deviceType, deviceIndex); };

    std::vector<std::pair<void const*, size_t>> pieces;
    std::vector<Nn::DataView>                   hostFrames;  // Keeps host copies of frames on other devices alive
    size_t const                                frameBytes = frames_.front().size() * sizeof(f32);
    size_t const                                bytes      = frames_.size() * frameBytes;
    if (std::none_of(frames_.begin(), frames_.end(), isOnTarget)) {
        // A single upload is faster than one per frame
        TRY(setupHost());
        pieces.emplace_back(host_.data<f32>(), bytes);
    }
    else {
        for (auto const& frame : frames_) {
            void const* data = nullptr;
            if (isOnTarget(frame)) {
                data = frame.deviceData();
            }
            else {
                hostFrames.push_back(TRY(frame.toHost()));
                data = hostFrames.back().data();
            }
            // Frames usually are consecutive parts of the same tensor, which are copied at once
            if (not pieces.empty() and static_cast<char const*>(pieces.back().first) + pieces.back().second == data) {
                pieces.back().second += frameBytes;
            }
            else {
                pieces.emplace_back(data, frameBytes);
            }
        }
    }

    uploaded_ = false;  // until the copy below succeeded
    if (bytes > deviceCapacity_ or deviceType != deviceType_ or deviceIndex != deviceIndex_) {
        // Waits for pending work on the old memory
        Nn::freeDeviceMemory(deviceType_, device_);
        device_         = nullptr;
        deviceCapacity_ = 0ul;
        deviceType_     = deviceType;
        deviceIndex_    = deviceIndex;
        device_         = TRY(Nn::allocateDeviceMemory(deviceType_, deviceIndex_, bytes));
        deviceCapacity_ = bytes;
    }
    // Synchronous: runs that read the old data have finished (session runs synchronize their outputs), and the frames
    // may be released right afterwards
    TRY(Nn::copyToDevice(deviceType_, device_, pieces));
    uploaded_ = true;
    return Core::Status();
}

Core::Expected<Value> singleFrameInput(Nn::DataView const& frame, Session const& session) {
    std::vector<int64_t> shape = {1l, static_cast<int64_t>(frame.size())};
    if (frame.isOnDevice(session.deviceType(), session.deviceIndex())) {
        // Session runs don't write to their inputs
        return Value::wrapDeviceMemory(const_cast<f32*>(frame.deviceData()), shape, session.deviceType(), session.deviceIndex());
    }
    Nn::DataView hostFrame = TRY(frame.toHost());
    return Value::create(hostFrame.data(), shape);
}

}  // namespace Onnx
