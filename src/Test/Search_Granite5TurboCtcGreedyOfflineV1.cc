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

#include <algorithm>
#include <numeric>
#include <random>

#include <Search/CudaSearch/Kernels/Granite5TurboCtcGreedyOfflineV1/Kernel.hh>
#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/SafetensorsFile.hh>
#include <Test/UnitTest.hh>

namespace {

using Search::CudaSearchKernel;

constexpr size_t ENC = 1024, LABELS = 16384, BLANK = 0;
constexpr u32    BIAS_LABEL = 16383;  // Wins if the encoder state is 0

typedef std::vector<f32> Vector;
typedef std::vector<u32> Labels;

/*
 * The rows of the weight matrix are random and thus nearly orthogonal. If the encoder state is the row of a label, the
 * score of this label is about 340, and the scores of all others are below 100.
 */
std::map<std::string, Test::Tensor> createModel() {
    std::mt19937 generator(1);
    Vector       weight(LABELS * ENC), bias(LABELS, 0.0f);
    std::generate(weight.begin(), weight.end(), [&] { return generator() / 4294967296.0f * 2.0f - 1.0f; });
    bias[BIAS_LABEL] = 1.0f;
    return {{"ctc_head.weight", {{LABELS, ENC}, weight}}, {"ctc_head.bias", {{LABELS}, bias}}};
}

}  // namespace

class TestGranite5TurboCtcGreedyOfflineV1 : public Test::Fixture {
protected:
    Test::Directory                     directory_;
    std::string                         path_  = Core::joinPaths(directory_.path(), "model.safetensors");
    std::map<std::string, Test::Tensor> model_ = createModel();

    std::unique_ptr<CudaSearchKernel> createKernel(size_t maxSegments, size_t maxSegmentFrames) {
        Test::writeSafetensors(path_, model_);
        return Test::expectValue(Search::Granite5TurboCtcGreedyOfflineV1::create(path_, maxSegments, maxSegmentFrames));
    }

    // Encoder states for which the given labels are the best ones of the frames
    CudaSearchKernel::Chunk chunk(Labels const& labels) const {
        Vector const& weight = model_.at("ctc_head.weight").values;
        Vector        states;
        for (u32 label : labels) {
            states.insert(states.end(), weight.begin() + label * ENC, weight.begin() + (label + 1) * ENC);
        }
        return {Test::DeviceTensor(states).view(), labels.size()};
    }

    static std::string toString(CudaSearchKernel::Result const& result) {
        std::string text;
        for (auto const& label : result.labels) {
            text += std::to_string(label.id) + ":" + std::to_string(label.frame) + " ";
        }
        return text;
    }
};

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, FindsEveryLabel) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Labels labels(LABELS);
    std::iota(labels.begin(), labels.end(), 0u);
    std::shuffle(labels.begin(), labels.end(), std::mt19937(2));

    // Segments with different lengths including 0
    std::vector<std::vector<CudaSearchKernel::Chunk>> segments;
    std::vector<std::string>                          expected;
    for (size_t begin = 0ul, length = 0ul; begin < LABELS; begin += length, length = (length + 37ul) % 300ul) {
        length = std::min(length, LABELS - begin);
        Labels const segment(labels.begin() + begin, labels.begin() + begin + length);
        segments.emplace_back();
        if (length > 0ul) {
            segments.back().push_back(chunk(segment));
        }
        std::string& text = expected.emplace_back();
        for (size_t t = 0ul; t < length; ++t) {
            if (segment[t] != BLANK) {
                text += std::to_string(segment[t]) + ":" + std::to_string(t) + " ";
            }
        }
    }
    auto kernel = createKernel(segments.size(), 300);
    // In a different order the second time, since nothing may be left over from the last batch
    for (int run = 0; run < 2; ++run) {
        auto const results = Test::expectValue(kernel->decode(segments));
        EXPECT_EQ(segments.size(), results.size());
        for (size_t i = 0ul; i < results.size(); ++i) {
            EXPECT_EQ(expected[i], toString(results[i]));
        }
        std::reverse(segments.begin(), segments.end());
        std::reverse(expected.begin(), expected.end());
    }
}

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, MergesRepeatedLabelsOfASegment) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto       kernel  = createKernel(4, 7);
    auto const results = Test::expectValue(kernel->decode({
            {chunk({5, 5, BLANK, 5, 7, 7, 5})},
            {chunk({5, 5}), chunk({5, 6})},  // Repeated in the next chunk
            {chunk({6, BLANK})},             // Same label as at the end of the segment before
            {},
    }));
    EXPECT_EQ(std::string("5:0 5:3 7:4 5:6 "), toString(results[0]));
    EXPECT_EQ(std::string("5:0 6:3 "), toString(results[1]));
    EXPECT_EQ(std::string("6:0 "), toString(results[2]));
    EXPECT_EQ(std::string(), toString(results[3]));
}

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, AddsTheBias) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto kernel = createKernel(1, 1);
    EXPECT_EQ(std::to_string(BIAS_LABEL) + ":0 ", toString(Test::expectValue(kernel->decode({{{Test::DeviceTensor(Vector(ENC)).view(), 1}}})).front()));
}

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, DecodesBatchWithoutFrames) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto       kernel  = createKernel(2, 1);
    auto const results = Test::expectValue(kernel->decode({{}, {}}));
    EXPECT_EQ(size_t(2), results.size());
    EXPECT_EQ(std::string(), toString(results[0]) + toString(results[1]));
}

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, DecodesLargestBatch) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    // The segments share the memory of 5 different ones
    std::vector<CudaSearchKernel::Chunk> chunks;
    for (u32 label = 1u; label <= 5u; ++label) {
        chunks.push_back(chunk(Labels(1024, label)));
    }
    std::vector<std::vector<CudaSearchKernel::Chunk>> segments;
    for (size_t i = 0ul; i < 4096ul; ++i) {
        segments.push_back({chunks[i % 5]});
    }
    auto       kernel  = createKernel(segments.size(), 1024);
    auto const results = Test::expectValue(kernel->decode(segments));
    EXPECT_EQ(segments.size(), results.size());
    for (size_t i = 0ul; i < results.size(); ++i) {
        EXPECT_EQ(std::to_string(i % 5 + 1) + ":0 ", toString(results[i]));
    }
}

TEST_F(Search, TestGranite5TurboCtcGreedyOfflineV1, RejectsOtherModelsAndSizes) {
    using Core::StatusCode;
    using Search::Granite5TurboCtcGreedyOfflineV1::create;
    Test::writeSafetensors(path_, model_);
    EXPECT_TRUE(Test::errorCode(create(path_, 10000, 1000)) == StatusCode::InvalidArgument);
    // Output layer of a model with other labels
    model_["ctc_head.weight"] = {{1000, ENC}, Vector(1000 * ENC)};
    Test::writeSafetensors(path_, model_);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 1)) == StatusCode::InvalidArgument);
}
