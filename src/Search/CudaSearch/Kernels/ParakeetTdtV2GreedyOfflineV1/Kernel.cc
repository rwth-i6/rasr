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

#include <algorithm>

#include <Math/Blas.hh>

#include "../../Safetensors.hh"
#include "../CudaData.hh"
#include "Decoder.hh"

namespace Search {
namespace ParakeetTdtV2GreedyOfflineV1 {

namespace {

constexpr size_t maxFramesPerSegment = 1ul << 16;  // Labels and frames are returned with 16 bits each
constexpr size_t maxFramesPerBatch   = 1ul << 22;  // The number of tiles of the encoder projection has 16 bits

Core::Status toStatus(std::exception const& error) {
    return Core::Status(Core::StatusCode::Internal, std::string("parakeet-tdt-v2_greedy_offline_v1: ") + error.what());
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
        std::vector<Nn::DataView> data;  // Keeps copies alive until the search is finished
        std::vector<InputChunk>   chunks;
        std::vector<int>          lengths;
        int                       totalFrames = 0;
        for (auto const& segment : segments) {
            int length = 0;
            for (auto const& chunk : segment) {
                data.push_back(TRY(toCudaDevice(chunk.data)));
                chunks.push_back({data.back().deviceData(), totalFrames + length, int(chunk.nFrames)});
                length += chunk.nFrames;
            }
            lengths.push_back(length);
            totalFrames += length;
        }
        std::vector<Result> results;
        try {
            for (auto const& labels : decoder_.decode(chunks, lengths)) {
                Result& result = results.emplace_back();
                for (u32 label : labels) {
                    result.labels.push_back({label >> 16, label & 0xffff});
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

}  // namespace

Core::Expected<std::unique_ptr<CudaSearchKernel>> create(std::string const& modelFile, size_t maxSegments, size_t maxSegmentFrames) {
    if (maxSegmentFrames > maxFramesPerSegment or maxSegments * maxSegmentFrames > maxFramesPerBatch) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidArgument, "parakeet-tdt-v2_greedy_offline_v1 supports at most " + std::to_string(maxFramesPerSegment) + " frames per segment and " + std::to_string(maxFramesPerBatch) + " frames per batch"));
    }
    size_t const      H     = HIDDEN;
    size_t const      nOut  = N_LABELS + 1 + N_DURATIONS;
    std::string const lstm  = "decoder.prediction.dec_rnn.lstm.";
    auto const        model = TRY(Safetensors::load(modelFile));

    auto const embedding = TRY(model.tensor("decoder.prediction.embed.weight", {N_LABELS + 1, H}));
    auto const ih1       = TRY(model.tensor(lstm + "weight_ih_l0", {4 * H, H}));
    auto const hh1       = TRY(model.tensor(lstm + "weight_hh_l0", {4 * H, H}));
    auto const ih2       = TRY(model.tensor(lstm + "weight_ih_l1", {4 * H, H}));
    auto const hh2       = TRY(model.tensor(lstm + "weight_hh_l1", {4 * H, H}));
    auto       bias1     = TRY(model.tensor(lstm + "bias_ih_l0", {4 * H}));
    auto const biasHh1   = TRY(model.tensor(lstm + "bias_hh_l0", {4 * H}));
    auto       bias2     = TRY(model.tensor(lstm + "bias_ih_l1", {4 * H}));
    auto const biasHh2   = TRY(model.tensor(lstm + "bias_hh_l1", {4 * H}));
    auto const pred      = TRY(model.tensor("joint.pred.weight", {H, H}));
    auto const predBias  = TRY(model.tensor("joint.pred.bias", {H}));
    auto const enc       = TRY(model.tensor("joint.enc.weight", {H, ENCODER_DIM}));
    auto const encBias   = TRY(model.tensor("joint.enc.bias", {H}));
    auto const out       = TRY(model.tensor("joint.joint_net.2.weight", {nOut, H}));
    auto const outBias   = TRY(model.tensor("joint.joint_net.2.bias", {nOut}));
    std::transform(bias1.begin(), bias1.end(), biasHh1.begin(), bias1.begin(), std::plus<f32>());
    // In double precision, so that the result doesn't depend on the order of the sums in the BLAS library
    std::vector<f64> const embeddingF64(embedding.begin(), embedding.end()), ih1F64(ih1.begin(), ih1.end());
    std::vector<f64>       product;
    for (size_t label = 0ul; label <= N_LABELS; ++label) {
        product.insert(product.end(), bias1.begin(), bias1.end());
    }
    Math::gemm<f64>(CblasRowMajor, CblasNoTrans, CblasTrans, N_LABELS + 1, 4 * H, H, 1.0, embeddingF64.data(), H, ih1F64.data(), H, 1.0, product.data(), 4 * H);
    std::vector<f32> const firstLayer(product.begin(), product.end());
    std::transform(bias2.begin(), bias2.end(), biasHh2.begin(), bias2.begin(), std::plus<f32>());

    Decoder::Weights const weights{firstLayer.data(), hh1.data(), ih2.data(), hh2.data(), bias2.data(),
                                   pred.data(), predBias.data(), enc.data(), encBias.data(), out.data(), outBias.data()};
    try {
        return std::make_unique<Kernel>(weights, maxSegments, maxSegmentFrames);
    }
    catch (std::exception const& error) {
        return std::unexpected(toStatus(error));
    }
}

}  // namespace ParakeetTdtV2GreedyOfflineV1
}  // namespace Search
