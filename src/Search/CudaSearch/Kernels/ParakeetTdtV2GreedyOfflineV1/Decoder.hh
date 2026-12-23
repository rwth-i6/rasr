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
#ifndef PARAKEET_TDT_V2_GREEDY_OFFLINE_V1_DECODER_HH
#define PARAKEET_TDT_V2_GREEDY_OFFLINE_V1_DECODER_HH

// No headers of RASR here, since nvcc doesn't support C++23
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace Search {
namespace ParakeetTdtV2GreedyOfflineV1 {

constexpr int ENCODER_DIM = 1024;
constexpr int HIDDEN      = 640;   // LSTM layers and joint
constexpr int N_LABELS    = 1024;  // Followed by blank in the output layer
constexpr int N_DURATIONS = 5;     // 0 to 4 frames
constexpr int MAX_SYMBOLS = 10;    // Labels per frame

// Consecutive encoder states in memory of the current CUDA device, aligned to 16 bytes
struct InputChunk {
    float const* data;
    int          firstFrame;  // In the concatenation of all segments
    int          nFrames;     // At least 1
};

/*
 * GPU memory and launch of the kernel, on the current CUDA device. Failures are thrown as `std::exception`.
 */
class Decoder {
public:
    // Host pointers in the layout of PyTorch, including the order of the LSTM gates
    struct Weights {
        float const* firstLayer;       // [1025, 2560], input part of the first LSTM layer for each label, including the biases
        float const *hh1, *ih2, *hh2;  // [2560, 640]
        float const* bias2;            // [2560], sum of both biases of PyTorch
        float const *pred, *predBias;  // [640, 640], [640]
        float const *enc, *encBias;    // [640, 1024], [640]
        float const *out, *outBias;    // [1030, 640], [1030]
    };

    Decoder(Weights const& weights, int maxSegments, int maxSegmentFrames);
    ~Decoder();
    Decoder(Decoder const&)            = delete;
    Decoder& operator=(Decoder const&) = delete;

    // `lengths`: frames per segment, within the limits given to the constructor
    // Returns label << 16 | frame for each segment
    std::vector<std::vector<uint32_t>> decode(std::vector<InputChunk> const& chunks, std::vector<int> const& lengths);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace ParakeetTdtV2GreedyOfflineV1
}  // namespace Search

#endif  // PARAKEET_TDT_V2_GREEDY_OFFLINE_V1_DECODER_HH
