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

#include "DataView.hh"

namespace Nn {

DataView::DataView(DataView const& dataView)
        : dataPtr_(dataView.dataPtr_), size_(dataView.size_), deviceTensor_(dataView.deviceTensor_) {
}

DataView::DataView(DataView const& dataView, size_t size, size_t offset)
        : dataPtr_(dataView.dataPtr_, dataView.dataPtr_.get() + offset), size_(size), deviceTensor_(dataView.deviceTensor_) {
}

DataView::DataView(std::shared_ptr<f32 const[]> const& ptr, size_t size, size_t offset)
        : size_(size) {
    // Use aliasing constructor to create sub-shared_ptr that shares ownership with the original one but points to offset memory location
    dataPtr_ = std::shared_ptr<f32 const[]>(ptr, ptr.get() + offset);
}

DataView::DataView(Core::TsRef<Mm::Feature::Vector const> const& featureVectorRef)
        : size_(featureVectorRef->size()) {
    // Copy Ref in custom deleter to keep it alive
    dataPtr_ = std::shared_ptr<f32 const[]>(
            featureVectorRef->data(),
            [featureVectorRef](f32 const[]) mutable {});
}

DataView::DataView(std::shared_ptr<f32 const[]> const& ptr, size_t size, DeviceType deviceType, int deviceIndex)
        : dataPtr_(ptr), size_(size) {
    if (deviceType != DeviceType::CPU) {
        deviceTensor_.reset(new DeviceTensor{.data = ptr, .size = size, .deviceType = deviceType, .deviceIndex = deviceIndex});
    }
}

bool DataView::isOnDevice(DeviceType deviceType, int deviceIndex) const {
    return isOnDevice() and deviceTensor_->deviceType == deviceType and deviceTensor_->deviceIndex == deviceIndex;
}

Core::Expected<DataView> DataView::toHost() const {
    if (not isOnDevice()) {
        return *this;
    }
    std::lock_guard<std::mutex> lock(deviceTensor_->hostCopyMutex);
    if (not deviceTensor_->hostCopy) {
        std::shared_ptr<f32[]> hostCopy(new f32[deviceTensor_->size]);
        TRY(copyDeviceToHost(deviceTensor_->deviceType, hostCopy.get(), deviceTensor_->data.get(), deviceTensor_->size * sizeof(f32)));
        deviceTensor_->hostCopy = hostCopy;
    }
    return DataView(deviceTensor_->hostCopy, size_, dataPtr_.get() - deviceTensor_->data.get());
}

#ifdef MODULE_ONNX
DataView::DataView(Onnx::Value&& value) {
    // Move Onnx value into a shared_ptr to enable ref counting without requiring a copy
    auto valuePtr = std::make_shared<Onnx::Value>(std::move(value));

    // Create f32 shared_ptr based on Onnx value shared_ptr
    dataPtr_ = std::shared_ptr<f32 const[]>(
            valuePtr->rawData<f32>(),
            [valuePtr](f32 const[]) mutable {});

    size_ = 1ul;
    for (int d = 0ul; d < valuePtr->numDims(); ++d) {
        size_ *= valuePtr->dimSize(d);
    }

    if (valuePtr->isOnDevice()) {
        *this = DataView(dataPtr_, size_, valuePtr->deviceType(), valuePtr->deviceIndex());
    }
}
#endif

#ifdef MODULE_PYTHON
DataView::DataView(pybind11::array_t<f32> const& array, size_t size, size_t offset)
        : size_(size) {
    // Copy array (increasing its ref counter) in custom deleter to keep it alive
    dataPtr_ = std::shared_ptr<f32 const[]>(
            array.data() + offset,
            [array](f32 const[]) mutable {});
}
#endif

}  // namespace Nn
