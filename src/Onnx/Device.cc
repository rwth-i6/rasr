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

void unsupported(DeviceType type, char const* what) {
    Core::Application::us()->criticalError("Onnx: %s on a %s device requires RASR compiled with its module (e.g. MODULE_CUDA)", what, deviceTypeName(type));
}

#ifdef MODULE_CUDA
void checkCuda(cudaError_t status, char const* what) {
    if (status != cudaSuccess) {
        Core::Application::us()->criticalError("Onnx: %s failed: %s", what, cudaGetErrorString(status));
    }
}

// Makes `deviceIndex` the current CUDA device of the calling thread for its lifetime
class CudaDeviceScope {
public:
    CudaDeviceScope(int deviceIndex)
            : previous_(0) {
        checkCuda(cudaGetDevice(&previous_), "Getting the current CUDA device");
        if (previous_ != deviceIndex) {
            checkCuda(cudaSetDevice(deviceIndex), "Selecting a CUDA device");
        }
        else {
            previous_ = -1;
        }
    }

    ~CudaDeviceScope() {
        if (previous_ >= 0) {
            cudaSetDevice(previous_);
        }
    }

private:
    int previous_;  // -1: unchanged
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

void* allocateDeviceMemory(DeviceType type, int deviceIndex, size_t bytes) {
    switch (type) {
        case DeviceType::CPU: {
            void* data = std::malloc(bytes);
            if (data == nullptr) {
                Core::Application::us()->criticalError("Onnx: allocating %zu bytes of host memory failed", bytes);
            }
            return data;
        }
        case DeviceType::CUDA: {
#ifdef MODULE_CUDA
            CudaDeviceScope scope(deviceIndex);
            void*           data = nullptr;
            checkCuda(cudaMalloc(&data, bytes), "Allocating CUDA device memory (cudaMalloc)");
            return data;
#else
            unsupported(type, "Allocating memory");
            return nullptr;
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
            cudaError_t status = cudaFree(data);
            if (status != cudaErrorCudartUnloading) {
                checkCuda(status, "Freeing CUDA device memory (cudaFree)");
            }
            return;
#else
            unsupported(type, "Freeing memory");
            return;
#endif
        }
    }
    defect();
}

void copyHostToDevice(DeviceType type, void* deviceData, void const* hostData, size_t bytes) {
    switch (type) {
        case DeviceType::CPU:
            std::memcpy(deviceData, hostData, bytes);
            return;
        case DeviceType::CUDA:
#ifdef MODULE_CUDA
            checkCuda(cudaMemcpyAsync(deviceData, hostData, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread), "Copying to the CUDA device (cudaMemcpyAsync)");
            checkCuda(cudaStreamSynchronize(cudaStreamPerThread), "Waiting for the copy to the CUDA device");
            return;
#else
            unsupported(type, "Copying memory");
            return;
#endif
    }
    defect();
}

void copyDeviceToHost(DeviceType type, void* hostData, void const* deviceData, size_t bytes) {
    switch (type) {
        case DeviceType::CPU:
            std::memcpy(hostData, deviceData, bytes);
            return;
        case DeviceType::CUDA:
#ifdef MODULE_CUDA
            checkCuda(cudaMemcpyAsync(hostData, deviceData, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread), "Copying from the CUDA device (cudaMemcpyAsync)");
            checkCuda(cudaStreamSynchronize(cudaStreamPerThread), "Waiting for the copy from the CUDA device");
            return;
#else
            unsupported(type, "Copying memory");
            return;
#endif
    }
    defect();
}

void synchronizeDevice(DeviceType type, int deviceIndex) {
    switch (type) {
        case DeviceType::CPU:
            return;
        case DeviceType::CUDA: {
#ifdef MODULE_CUDA
            CudaDeviceScope scope(deviceIndex);
            checkCuda(cudaDeviceSynchronize(), "Synchronizing the CUDA device");
            return;
#else
            unsupported(type, "Synchronizing");
            return;
#endif
        }
    }
    defect();
}

}  // namespace Onnx
