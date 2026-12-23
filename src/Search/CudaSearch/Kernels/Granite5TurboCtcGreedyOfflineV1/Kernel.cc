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
namespace Granite5TurboCtcGreedyOfflineV1 {

namespace {

constexpr size_t maxFramesPerBatch = 1ul << 22;  // Keeps the indices of frames and tiles within 32 bits

Core::Status toStatus(std::exception const& error) {
    return Core::Status(Core::StatusCode::Internal, std::string("granite-5.0-turboctc_greedy_offline_v1: ") + error.what());
}

class Kernel : public CudaSearchKernel {
public:
    Kernel(std::vector<f32> const& weight, std::vector<f32> const& bias, size_t maxSegments, size_t maxSegmentFrames)
            : decoder_(weight.data(), bias.data(), maxSegments * maxSegmentFrames),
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
        auto const batch   = TRY(InputBatch::create(segments));
        int        nFrames = 0;
        for (int length : batch.lengths) {
            nFrames += length;
        }
        std::vector<Result> results;
        try {
            uint16_t const* best = decoder_.decode(batch.chunks, nFrames);
            for (int length : batch.lengths) {
                Result& result = results.emplace_back();
                for (int t = 0; t < length; ++t) {
                    if (best[t] != BLANK and (t == 0 or best[t] != best[t - 1])) {
                        result.labels.push_back({best[t], u32(t)});
                    }
                }
                best += length;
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
    if (maxSegments * maxSegmentFrames > maxFramesPerBatch) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidArgument, "granite-5.0-turboctc_greedy_offline_v1 supports at most " + std::to_string(maxFramesPerBatch) + " frames per batch"));
    }
    auto const model  = TRY(Safetensors::load(modelFile));
    auto const weight = TRY(model.tensor("ctc_head.weight", {N_LABELS, ENCODER_DIM}));
    auto const bias   = TRY(model.tensor("ctc_head.bias", {N_LABELS}));
    try {
        return std::make_unique<Kernel>(weight, bias, maxSegments, maxSegmentFrames);
    }
    catch (std::exception const& error) {
        return std::unexpected(toStatus(error));
    }
}

}  // namespace Granite5TurboCtcGreedyOfflineV1
}  // namespace Search
