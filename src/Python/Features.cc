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
#include "Features.hh"

#include <memory>
#include <stdexcept>
#include <string>

#include <Nn/LabelScorer/Device.hh>

#include "dlpack/dlpack.h"

namespace py = pybind11;

namespace Python {

namespace {

// Take over the tensor of a DLPack capsule with the given name, it is released together with the returned pointer
template<typename ManagedTensor>
std::shared_ptr<ManagedTensor> takeTensor(py::capsule const& capsule, char const* name, char const* usedName) {
    auto* tensor = static_cast<ManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), name));
    if (tensor == nullptr or PyCapsule_SetName(capsule.ptr(), usedName) != 0) {
        throw py::error_already_set();
    }
    return std::shared_ptr<ManagedTensor>(tensor, [](ManagedTensor* managed) {
        if (managed->deleter != nullptr) {
            managed->deleter(managed);
        }
    });
}

bool isContiguous(DLTensor const& tensor) {
    if (tensor.strides == nullptr) {
        return true;
    }
    int64_t expectedStride = 1;
    for (int32_t d = tensor.ndim - 1; d >= 0; --d) {
        if (tensor.shape[d] != 1 and tensor.strides[d] != expectedStride) {
            return false;
        }
        expectedStride *= tensor.shape[d];
    }
    return true;
}

// `owner` keeps the data of the tensor alive
Features cudaFeatures(DLTensor const& tensor, std::shared_ptr<void> const& owner) {
    if (tensor.device.device_type != kDLCUDA) {
        throw py::type_error("Expected a tensor in CUDA memory");
    }
    if (tensor.dtype.code != kDLFloat or tensor.dtype.bits != 32 or tensor.dtype.lanes != 1) {
        throw py::type_error("Features in CUDA memory must be of type float32");
    }

    std::vector<size_t> shape(tensor.shape, tensor.shape + tensor.ndim);
    size_t              size = 1ul;
    for (size_t dim : shape) {
        size *= dim;
    }
    if (size > 0ul and not isContiguous(tensor)) {
        throw py::value_error("Features in CUDA memory must be contiguous");
    }

    auto status = Nn::synchronizeDefaultStream(Nn::DeviceType::CUDA, tensor.device.device_id);
    if (not status.ok()) {
        throw std::runtime_error(status.message());
    }

    auto const*                  data = reinterpret_cast<f32 const*>(static_cast<char const*>(tensor.data) + tensor.byte_offset);
    std::shared_ptr<f32 const[]> ptr(owner, data);
    return {Nn::DataView(ptr, size, Nn::DeviceType::CUDA, tensor.device.device_id), std::move(shape)};
}

Features featuresFromDlpack(py::object const& object) {
    // Ask the tensor's library to order its pending work before the legacy default stream. PyTorch doesn't support the
    // per-thread default stream here.
    int const   legacyDefaultStream = 1;
    py::object  dlpack              = object.attr("__dlpack__");
    py::capsule capsule;
    try {
        capsule = dlpack(py::arg("stream") = legacyDefaultStream, py::arg("max_version") = py::make_tuple(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION));
    }
    catch (py::error_already_set& error) {
        // Libraries that only support DLPack < 1.0 don't know `max_version`
        if (not error.matches(PyExc_TypeError)) {
            throw;
        }
        capsule = dlpack(py::arg("stream") = legacyDefaultStream);
    }

    if (PyCapsule_IsValid(capsule.ptr(), "dltensor_versioned")) {
        auto managed = takeTensor<DLManagedTensorVersioned>(capsule, "dltensor_versioned", "used_dltensor_versioned");
        if (managed->version.major != DLPACK_MAJOR_VERSION) {
            throw py::type_error("Unsupported DLPack version " + std::to_string(managed->version.major) + "." + std::to_string(managed->version.minor));
        }
        return cudaFeatures(managed->dl_tensor, managed);
    }
    auto managed = takeTensor<DLManagedTensor>(capsule, "dltensor", "used_dltensor");
    return cudaFeatures(managed->dl_tensor, managed);
}

bool isInCudaMemory(py::object const& object) {
    if (not py::hasattr(object, "__dlpack__") or not py::hasattr(object, "__dlpack_device__")) {
        return false;
    }
    return object.attr("__dlpack_device__")().cast<py::tuple>()[0].cast<int>() == kDLCUDA;
}

}  // namespace

Features featuresFromPython(py::object const& object) {
    if (isInCudaMemory(object)) {
        return featuresFromDlpack(object);
    }

    py::array_t<f32>    array(object);
    std::vector<size_t> shape(array.shape(), array.shape() + array.ndim());
    return {Nn::DataView(array, array.size()), std::move(shape)};
}

}  // namespace Python
