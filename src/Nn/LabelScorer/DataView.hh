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

#ifndef DATA_VIEW_HH
#define DATA_VIEW_HH

#include <memory>
#include <mutex>

#include <Core/Expected.hh>
#include <Mm/Feature.hh>

#include "Device.hh"

#ifdef MODULE_ONNX
#include <Onnx/Value.hh>
#endif

#ifdef MODULE_PYTHON
#pragma push_macro("ensure")  // Macro duplication in numpy.h
#undef ensure
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#pragma pop_macro("ensure")
#endif

namespace Nn {

/*
 * This class encapsulates a std::shared_ptr and a size. The internal shared_ptr is tied
 * to the lifetime of the original data container in order to make sure
 * it stays valid as long as the view is alive.
 *
 * It can be initialized using various data containers such as a
 * Core::TsRef<Mm::Feature::Vector>, another shared_ptr, an Onnx::Value
 * or a pybind11::array_t.
 *
 * The data can also be in the memory of a device such as a GPU. It stays there until `toHost` is called.
 * Consumers that need the values in host memory have to call `toHost` first, consumers that compute on
 * the same device can use `deviceData` directly.
 */
class DataView {
public:
    DataView(DataView const& dataView);
    DataView(DataView const& dataView, size_t size, size_t offset = 0ul);
    DataView(Core::TsRef<Mm::Feature::Vector const> const& featureVectorRef);
    DataView(std::shared_ptr<f32 const[]> const& ptr, size_t size, size_t offset = 0ul);

    // View on data in the memory of the given device, on which all work that writes the data must have finished
    // `ptr` keeps the data alive
    DataView(std::shared_ptr<f32 const[]> const& ptr, size_t size, DeviceType deviceType, int deviceIndex);

#ifdef MODULE_ONNX
    // The value can be in host or device memory
    DataView(Onnx::Value&& value);
#endif

#ifdef MODULE_PYTHON
    DataView(pybind11::array_t<f32> const& array, size_t size, size_t offset = 0ul);
#endif

    // Data in host memory, not available for a view on device memory
    f32 const* data() const {
        verify(not isOnDevice());
        return dataPtr_.get();
    }

    f32 operator[](size_t idx) const {
        verify(idx < size_);
        return data()[idx];
    }

    size_t size() const {
        return size_;
    }

    // Whether the data is in memory of a device, i.e. not in host memory
    bool isOnDevice() const {
        return deviceTensor_ != nullptr;
    }

    bool isOnDevice(DeviceType deviceType, int deviceIndex) const;

    // Pointer to the data in device memory, not available for a view on host memory
    f32 const* deviceData() const {
        verify(isOnDevice());
        return dataPtr_.get();
    }

    // View on the same data in host memory, which is the view itself if the data is there already
    // The first call copies the whole tensor that this view is a part of. All other views on that tensor share the copy.
    Core::Expected<DataView> toHost() const;

private:
    // Tensor in device memory, shared by all views on parts of it
    struct DeviceTensor {
        std::shared_ptr<f32 const[]> data;
        size_t                       size;
        DeviceType                   deviceType;
        int                          deviceIndex;
        std::mutex                   hostCopyMutex;
        std::shared_ptr<f32 const[]> hostCopy;  // Created by the first `toHost`
    };

    std::shared_ptr<f32 const[]>  dataPtr_;  // In device memory if `deviceTensor_` is set
    size_t                        size_;
    std::shared_ptr<DeviceTensor> deviceTensor_;  // nullptr for data in host memory
};

}  // namespace Nn

#endif  // DATA_VIEW_HH
