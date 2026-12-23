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
#ifndef DEVICE_HH
#define DEVICE_HH

#include <cstddef>
#include <utility>
#include <vector>

#include <Core/Expected.hh>
#include <Core/Status.hh>

namespace Nn {

/*
 * Kind of memory a tensor lives in. This is the device, not the execution provider of onnxruntime: e.g. the CUDA and
 * the TensorRT execution providers both run on CUDA devices.
 * Besides the execution provider setup in `Onnx::Session`, the functions below are the only place in `Nn` label scorers
 * and `Onnx` that calls the API of a device, so code elsewhere stays device independent.
 * A device is identified by its type and its index among the devices of that type (always 0 for CPU).
 * Failures are returned, except in `freeDeviceMemory` (called from destructors), where they are critical errors.
 */
enum class DeviceType {
    CPU,
    CUDA
};

char const* deviceTypeName(DeviceType type);

// Allocate `bytes` on the given device (the current device of the calling thread is left unchanged)
Core::Expected<void*> allocateDeviceMemory(DeviceType type, int deviceIndex, size_t bytes);

// Free memory from `allocateDeviceMemory` (nullptr is ignored), also safe at program exit after the device API shut down
void freeDeviceMemory(DeviceType type, void* data);

/*
 * Synchronous copies between host memory and memory of a device of the given type.
 * For CUDA they run on the calling thread's per-thread default stream and wait only for that stream, so they don't
 * wait for (or block) work of other sessions on the device, as the legacy default stream would. They are not ordered
 * against work still queued on a session's stream: session runs synchronize their outputs before they return, but
 * device data written asynchronously elsewhere needs `synchronizeDevice` or `synchronizeDefaultStream` first.
 */

// Copy pieces, given as pointer and size in bytes, one after another to `deviceData`
// Each piece is in host memory or in memory of a device of the given type
Core::Status copyToDevice(DeviceType type, void* deviceData, std::vector<std::pair<void const*, size_t>> const& pieces);
Core::Status copyDeviceToHost(DeviceType type, void* hostData, void const* deviceData, size_t bytes);

// Wait for all work on the given device
Core::Status synchronizeDevice(DeviceType type, int deviceIndex);

// Wait for the work on the default stream of the given device (for CUDA the legacy default stream)
Core::Status synchronizeDefaultStream(DeviceType type, int deviceIndex);

}  // namespace Nn

#endif  // DEVICE_HH
