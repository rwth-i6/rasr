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
#include "CudaData.hh"

namespace Search {

Core::Expected<Nn::DataView> toCudaDevice(Nn::DataView const& data) {
    constexpr auto cuda = Nn::DeviceType::CUDA;
    if (data.isOnDevice(cuda, 0) and reinterpret_cast<uintptr_t>(data.deviceData()) % 16 == 0) {
        return data;
    }
    void const* const source = data.isOnDevice() ? data.deviceData() : data.data();
    size_t const      bytes  = data.size() * sizeof(f32);
    void* const       memory = TRY(Nn::allocateDeviceMemory(cuda, 0, bytes));

    std::shared_ptr<f32 const[]> const copy(static_cast<f32 const*>(memory), [](f32 const* p) { Nn::freeDeviceMemory(Nn::DeviceType::CUDA, const_cast<f32*>(p)); });
    TRY(Nn::copyToDevice(cuda, memory, {{source, bytes}}));
    return Nn::DataView(copy, data.size(), cuda, 0);
}

Core::Expected<InputBatch> InputBatch::create(std::vector<std::vector<CudaSearchKernel::Chunk>> const& segments) {
    InputBatch batch;
    int        firstFrame = 0;
    for (auto const& segment : segments) {
        int const segmentBegin = firstFrame;
        for (auto const& chunk : segment) {
            batch.data.push_back(TRY(toCudaDevice(chunk.data)));
            batch.chunks.push_back({batch.data.back().deviceData(), firstFrame, int(chunk.nFrames)});
            firstFrame += chunk.nFrames;
        }
        batch.lengths.push_back(firstFrame - segmentBegin);
    }
    return batch;
}

}  // namespace Search
