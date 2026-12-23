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
#ifndef _ONNX_DEVICE_HH
#define _ONNX_DEVICE_HH

#include <onnxruntime_cxx_api.h>

#include <Nn/LabelScorer/Device.hh>

namespace Onnx {

using Nn::DeviceType;

// Memory info for tensors on the given device, e.g. to create tensors over existing memory or to bind session outputs
Ort::MemoryInfo deviceMemoryInfo(DeviceType type, int deviceIndex = 0);

// Device of the memory described by `info`, e.g. of a tensor. Memory of an unsupported device is a critical error.
DeviceType deviceTypeOf(Ort::ConstMemoryInfo const& info);
int        deviceIndexOf(Ort::ConstMemoryInfo const& info);

}  // namespace Onnx

#endif  // _ONNX_DEVICE_HH
