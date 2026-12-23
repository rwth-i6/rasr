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
#ifndef CUDA_SEARCH_INPUT_CHUNK_HH
#define CUDA_SEARCH_INPUT_CHUNK_HH

// Included by CUDA files: no headers of RASR here, since nvcc doesn't support C++23

namespace Search {

// Consecutive encoder states in memory of the current CUDA device, aligned to 16 bytes
struct InputChunk {
    float const* data;
    int          firstFrame;  // In the concatenation of all segments
    int          nFrames;     // At least 1
};

}  // namespace Search

#endif  // CUDA_SEARCH_INPUT_CHUNK_HH
