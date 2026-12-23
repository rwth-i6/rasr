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
#ifndef GRANITE_5_TURBOCTC_GREEDY_OFFLINE_V1_DECODER_HH
#define GRANITE_5_TURBOCTC_GREEDY_OFFLINE_V1_DECODER_HH

// No headers of RASR here, since nvcc doesn't support C++23
#include <cstdint>
#include <vector>

#include "../InputChunk.hh"

namespace Search {
namespace Granite5TurboCtcGreedyOfflineV1 {

constexpr int ENCODER_DIM = 1024;
constexpr int N_LABELS    = 16384;  // Including blank
constexpr int BLANK       = 0;

/*
 * GPU memory and launch of the kernel, on CUDA device 0. Failures are thrown as `std::exception`.
 */
class Decoder {
public:
    // `weight`: [16384, 1024], `bias`: [16384]
    Decoder(float const* weight, float const* bias, int maxFrames);
    ~Decoder();
    Decoder(Decoder const&)            = delete;
    Decoder& operator=(Decoder const&) = delete;

    // Best label of each of the `nFrames` frames in `chunks`. Valid until the next call.
    uint16_t const* decode(std::vector<InputChunk> const& chunks, int nFrames);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace Granite5TurboCtcGreedyOfflineV1
}  // namespace Search

#endif  // GRANITE_5_TURBOCTC_GREEDY_OFFLINE_V1_DECODER_HH
