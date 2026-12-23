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

#include <string>

#include <Core/Application.hh>
#include <Core/Assertions.hh>

namespace Onnx {

namespace {

// onnxruntime's name of the CUDA device allocator, which identifies tensors in CUDA device memory
char const* const cudaAllocatorName = "Cuda";

}  // namespace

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

}  // namespace Onnx
