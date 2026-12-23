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
#ifndef COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_DECODER_HH
#define COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_DECODER_HH

// No headers of RASR here, since nvcc doesn't support C++23
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../InputChunk.hh"

namespace Search {
namespace CohereTranscribe2GreedyEnOfflineV1 {

constexpr int ENCODER_DIM   = 1280;
constexpr int HIDDEN        = 1024;
constexpr int FEED_FORWARD  = 3072;
constexpr int LAYERS        = 8;
constexpr int HEADS         = 8;
constexpr int KEY_HEADS     = 4;  // Of the self attention, each is used by two heads
constexpr int HEAD_DIM      = 128;
constexpr int N_LABELS      = 16384;
constexpr int PROMPT[]      = {13764, 7, 4, 5, 221, 62};  // ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|en|>
constexpr int PROMPT_LENGTH = 6;
constexpr int END           = 3;    // <|endoftext|>
constexpr int MAX_POSITIONS = 256;  // Prompt and labels of a segment

/*
 * GPU memory and launch of the kernel, on CUDA device 0. Failures are thrown as `std::exception`.
 */
class Decoder {
public:
    typedef std::map<std::string, std::vector<float>> Weights;

    // `weights`: all tensors of the decoder and the projection of the encoder states by their names, without ".weight"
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

}  // namespace CohereTranscribe2GreedyEnOfflineV1
}  // namespace Search

#endif  // COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_DECODER_HH
