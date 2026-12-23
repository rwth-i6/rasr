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
#include "Kernel.hh"

#include "../../Safetensors.hh"
#include "../CudaData.hh"
#include "Decoder.hh"

namespace Search {
namespace CohereTranscribe2GreedyEnOfflineV1 {

namespace {

constexpr size_t maxFramesPerSegment = 2000;       // The attention weights of a segment are in shared memory
constexpr size_t maxFramesPerBatch   = 1ul << 22;  // Keeps the indices of frames and tiles within 32 bits

Core::Status toStatus(std::exception const& error) {
    return Core::Status(Core::StatusCode::Internal, std::string("cohere-transcribe-2.0_greedy-en_offline_v1: ") + error.what());
}

class Kernel : public CudaSearchKernel {
public:
    Kernel(Decoder::Weights const& weights, size_t maxSegments, size_t maxSegmentFrames)
            : decoder_(weights, maxSegments, maxSegmentFrames),
              maxSegments_(maxSegments),
              maxSegmentFrames_(maxSegmentFrames) {}

    size_t maxSegments() const override {
        return maxSegments_;
    }

    size_t maxSegmentFrames() const override {
        return maxSegmentFrames_;
    }

    size_t featureDim() const override {
        return ENCODER_DIM;
    }

    size_t nLabels() const override {
        return N_LABELS;
    }

    Core::Expected<std::vector<Result>> decode(std::vector<std::vector<Chunk>> const& segments) override {
        auto const          batch = TRY(InputBatch::create(segments));
        std::vector<Result> results;
        try {
            for (auto const& labels : decoder_.decode(batch.chunks, batch.lengths)) {
                Result& result = results.emplace_back();
                for (u32 label : labels) {
                    result.labels.push_back({label, u32(result.labels.size())});
                }
            }
        }
        catch (std::exception const& error) {
            return std::unexpected(toStatus(error));
        }
        return results;
    }

private:
    Decoder decoder_;
    size_t  maxSegments_, maxSegmentFrames_;
};

std::map<std::string, std::vector<size_t>> tensorShapes() {
    size_t const                               H = HIDDEN, F = FEED_FORWARD, K = KEY_HEADS * HEAD_DIM;
    std::map<std::string, std::vector<size_t>> shapes{{"multi_modal_projector.linear", {H, ENCODER_DIM}}, {"decoder.embed_tokens", {N_LABELS, H}}, {"decoder.norm", {H}}};
    for (int i = 0; i < LAYERS; ++i) {
        std::map<std::string, std::vector<size_t>> const layer{
                {"input_layernorm", {H}},
                {"self_attn.q_proj", {H, H}},
                {"self_attn.k_proj", {K, H}},
                {"self_attn.v_proj", {K, H}},
                {"self_attn.o_proj", {H, H}},
                {"self_attn.q_norm", {HEAD_DIM}},
                {"self_attn.k_norm", {HEAD_DIM}},
                {"post_attention_layernorm", {H}},
                {"encoder_attn.q_proj", {H, H}},
                {"encoder_attn.k_proj", {H, H}},
                {"encoder_attn.v_proj", {H, H}},
                {"encoder_attn.o_proj", {H, H}},
                {"encoder_attn.q_norm", {HEAD_DIM}},
                {"encoder_attn.k_norm", {HEAD_DIM}},
                {"final_layernorm", {H}},
                {"mlp.gate_proj", {F, H}},
                {"mlp.up_proj", {F, H}},
                {"mlp.down_proj", {H, F}},
        };
        for (auto const& [name, shape] : layer) {
            shapes["decoder.layers." + std::to_string(i) + "." + name] = shape;
        }
    }
    return shapes;
}

}  // namespace

Core::Expected<std::unique_ptr<CudaSearchKernel>> create(std::string const& modelFile, size_t maxSegments, size_t maxSegmentFrames) {
    if (maxSegmentFrames > maxFramesPerSegment or maxSegments * maxSegmentFrames > maxFramesPerBatch) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidArgument, "cohere-transcribe-2.0_greedy-en_offline_v1 supports at most " + std::to_string(maxFramesPerSegment) + " frames per segment and " + std::to_string(maxFramesPerBatch) + " frames per batch"));
    }
    auto const       model = TRY(Safetensors::load(modelFile));
    Decoder::Weights weights;
    for (auto const& [name, shape] : tensorShapes()) {
        weights[name] = TRY(model.tensor(name + ".weight", shape));
    }
    try {
        return std::make_unique<Kernel>(weights, maxSegments, maxSegmentFrames);
    }
    catch (std::exception const& error) {
        return std::unexpected(toStatus(error));
    }
}

}  // namespace CohereTranscribe2GreedyEnOfflineV1
}  // namespace Search
