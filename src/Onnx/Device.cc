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
#include "Device.hh"

#include <cstdlib>
#include <cstring>
#include <string>

#include <Core/Application.hh>
#include <Core/Assertions.hh>

#ifdef MODULE_CUDA
#include <cuda_runtime.h>
#endif

namespace Onnx {

namespace {

// onnxruntime's name of the CUDA device allocator, which identifies tensors in CUDA device memory
char const* const cudaAllocatorName = "Cuda";

#ifndef MODULE_CUDA
std::string unsupportedMessage(DeviceType type, char const* what) {
    return std::string("Onnx: ") + what + " on a " + deviceTypeName(type) + " device requires RASR compiled with its module (e.g. MODULE_CUDA)";
}

Core::Status unsupported(DeviceType type, char const* what) {
    return Core::Status(Core::StatusCode::FailedPrecondition, unsupportedMessage(type, what));
}
#else
Core::Status cudaStatus(cudaError_t error, char const* what) {
    if (error == cudaSuccess) {
        return Core::Status();
    }
    return Core::Status(Core::StatusCode::Internal, std::string("Onnx: ") + what + " failed: " + cudaGetErrorString(error));
}

// Makes `deviceIndex` the current CUDA device of the calling thread for its lifetime, if `status()` is OK
class CudaDeviceScope {
public:
    CudaDeviceScope(int deviceIndex)
            : status_(),
              previous_(-1) {
        int current = 0;
        status_     = cudaStatus(cudaGetDevice(&current), "Getting the current CUDA device");
        if (status_.ok() and current != deviceIndex) {
            status_ = cudaStatus(cudaSetDevice(deviceIndex), "Selecting a CUDA device");
            if (status_.ok()) {
                previous_ = current;
            }
        }
    }

    ~CudaDeviceScope() {
        if (previous_ >= 0) {
            cudaSetDevice(previous_);
        }
    }

    Core::Status const& status() const {
        return status_;
    }

private:
    Core::Status status_;
    int          previous_;  // -1: unchanged
};
#endif

}  // namespace

char const* deviceTypeName(DeviceType type) {
    switch (type) {
        case DeviceType::CPU:
            return "CPU";
        case DeviceType::CUDA:
            return "CUDA";
    }
    defect();
    return "";
}

Ort::MemoryInfo deviceMemoryInfo(DeviceType type, int deviceIndex) {
    switch (type) {
        case DeviceType::CPU:
            return Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        case DeviceType::CUDA:
            return Ort::MemoryInfo(cudaAllocatorName, OrtDeviceAllocator, deviceIndex, OrtMemTypeDefault);
    }
    defect();
    return Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
}

DeviceType deviceTypeOf(Ort::ConstMemoryInfo const& info) {
    if (info.GetDeviceType() == OrtMemoryInfoDeviceType_CPU) {
        return DeviceType::CPU;  // includes pinned host memory
    }
    std::string name = info.GetAllocatorName();
    if (info.GetDeviceType() == OrtMemoryInfoDeviceType_GPU and name == cudaAllocatorName) {
        return DeviceType::CUDA;
    }
    Core::Application::us()->criticalError("Onnx: tensor in memory of an unsupported device (allocator \"%s\")", name.c_str());
    return DeviceType::CPU;
}

int deviceIndexOf(Ort::ConstMemoryInfo const& info) {
    return deviceTypeOf(info) == DeviceType::CPU ? 0 : info.GetDeviceId();
}

Core::Expected<void*> allocateDeviceMemory(DeviceType type, int deviceIndex, size_t bytes) {
    switch (type) {
        case DeviceType::CPU: {
            void* data = std::malloc(bytes);
            if (data == nullptr) {
                return std::unexpected(Core::Status(Core::StatusCode::Internal, "Onnx: allocating " + std::to_string(bytes) + " bytes of host memory failed"));
            }
            return data;
        }
        case DeviceType::CUDA: {
#ifdef MODULE_CUDA
            CudaDeviceScope scope(deviceIndex);
            TRY(scope.status());
            void* data = nullptr;
            TRY(cudaStatus(cudaMalloc(&data, bytes), "Allocating CUDA device memory (cudaMalloc)"));
            return data;
#else
            return std::unexpected(unsupported(type, "Allocating memory"));
#endif
        }
    }
    defect();
    return nullptr;
}

void freeDeviceMemory(DeviceType type, void* data) {
    if (data == nullptr) {
        return;
    }
    switch (type) {
        case DeviceType::CPU:
            std::free(data);
            return;
        case DeviceType::CUDA: {
#ifdef MODULE_CUDA
            // cudaFree waits for pending work on the memory. At program exit the CUDA runtime may be gone already.
            cudaError_t error = cudaFree(data);
            if (error != cudaSuccess and error != cudaErrorCudartUnloading) {
                Core::Application::us()->criticalError("Onnx: freeing CUDA device memory (cudaFree) failed: %s", cudaGetErrorString(error));
            }
            return;
#else
            Core::Application::us()->criticalError("%s", unsupportedMessage(type, "Freeing memory").c_str());
            return;
#endif
        }
    }
    defect();
}

Core::Status copyHostToDevice(DeviceType type, void* deviceData, void const* hostData, size_t bytes) {
    switch (type) {
        case DeviceType::CPU:
            std::memcpy(deviceData, hostData, bytes);
            return Core::Status();
        case DeviceType::CUDA:
#ifdef MODULE_CUDA
            TRY(cudaStatus(cudaMemcpyAsync(deviceData, hostData, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread), "Copying to the CUDA device (cudaMemcpyAsync)"));
            return cudaStatus(cudaStreamSynchronize(cudaStreamPerThread), "Waiting for the copy to the CUDA device");
#else
            return unsupported(type, "Copying memory");
#endif
    }
    defect();
    return Core::Status();
}

Core::Status copyDeviceToHost(DeviceType type, void* hostData, void const* deviceData, size_t bytes) {
    switch (type) {
        case DeviceType::CPU:
            std::memcpy(hostData, deviceData, bytes);
            return Core::Status();
        case DeviceType::CUDA:
#ifdef MODULE_CUDA
            TRY(cudaStatus(cudaMemcpyAsync(hostData, deviceData, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread), "Copying from the CUDA device (cudaMemcpyAsync)"));
            return cudaStatus(cudaStreamSynchronize(cudaStreamPerThread), "Waiting for the copy from the CUDA device");
#else
            return unsupported(type, "Copying memory");
#endif
    }
    defect();
    return Core::Status();
}

Core::Status synchronizeDevice(DeviceType type, int deviceIndex) {
    switch (type) {
        case DeviceType::CPU:
            return Core::Status();
        case DeviceType::CUDA: {
#ifdef MODULE_CUDA
            CudaDeviceScope scope(deviceIndex);
            TRY(scope.status());
            return cudaStatus(cudaDeviceSynchronize(), "Synchronizing the CUDA device");
#else
            return unsupported(type, "Synchronizing");
#endif
        }
    }
    defect();
    return Core::Status();
}

}  // namespace Onnx
