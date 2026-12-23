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
#ifndef QWEN3_ASR_06B_GREEDY_EN_OFFLINE_V1_DECODER_HH
#define QWEN3_ASR_06B_GREEDY_EN_OFFLINE_V1_DECODER_HH

// No headers of RASR here, since nvcc doesn't support C++23
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../InputChunk.hh"

namespace Search {
namespace Qwen3Asr06BGreedyEnOfflineV1 {

constexpr int HIDDEN        = 1024;  // Also the size of the encoder states
constexpr int FEED_FORWARD  = 3072;
constexpr int LAYERS        = 28;
constexpr int HEADS         = 16;
constexpr int KEY_HEADS     = 8;  // Each is used by two consecutive heads of the query
constexpr int HEAD_DIM      = 128;
constexpr int N_LABELS      = 151936;
constexpr int PREFIX[]      = {151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669};      // Labels before the frames
constexpr int SUFFIX[]      = {151670, 151645, 198, 151644, 77091, 198, 11528, 6364, 151704};  // Labels after the frames
constexpr int PREFIX_LENGTH = 9;
constexpr int SUFFIX_LENGTH = 9;
constexpr int END[]         = {151643, 151645};  // <|endoftext|> <|im_end|>
constexpr int MAX_LABELS    = 250;               // Per segment
constexpr int MAX_FRAMES    = 600;               // Per segment

/*
 * GPU memory and launch of the kernel, on CUDA device 0. Failures are thrown as `std::exception`.
 */
class Decoder {
public:
    // Returns the values of a tensor of the language model, whose name is given without ".weight"
    typedef std::function<std::vector<float>(std::string const&)> Weights;

    Decoder(Weights const& weights, int maxSegments, int maxSegmentFrames);
    ~Decoder();
    Decoder(Decoder const&)            = delete;
    Decoder& operator=(Decoder const&) = delete;

    // `lengths`: frames per segment. Returns the labels of each segment without the prompt and the end label.
    std::vector<std::vector<uint32_t>> decode(std::vector<InputChunk> const& chunks, std::vector<int> const& lengths);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace Qwen3Asr06BGreedyEnOfflineV1
}  // namespace Search

#endif  // QWEN3_ASR_06B_GREEDY_EN_OFFLINE_V1_DECODER_HH
