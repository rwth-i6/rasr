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
#ifndef CUDA_SEARCH_CUDA_DATA_HH
#define CUDA_SEARCH_CUDA_DATA_HH

#include <vector>

#include "../CudaSearchKernel.hh"
#include "InputChunk.hh"

namespace Search {

// View on the same values in memory of CUDA device 0, aligned to 16 bytes as the vector types of CUDA need it.
// Only copies if necessary.
Core::Expected<Nn::DataView> toCudaDevice(Nn::DataView const& data);

// Encoder states of a batch in memory of CUDA device 0
struct InputBatch {
    std::vector<Nn::DataView> data;  // Keeps the memory alive
    std::vector<InputChunk>   chunks;
    std::vector<int>          lengths;  // Frames per segment

    static Core::Expected<InputBatch> create(std::vector<std::vector<CudaSearchKernel::Chunk>> const& segments);
};

}  // namespace Search

#endif  // CUDA_SEARCH_CUDA_DATA_HH
