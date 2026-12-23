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
#include <cmath>
#include <functional>
#include <random>

#include <Math/Blas.hh>
#include <Search/CudaSearch/Kernels/ParakeetTdtV2GreedyOfflineV1/Kernel.hh>
#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/SafetensorsFile.hh>
#include <Test/UnitTest.hh>

namespace {

using Search::CudaSearchKernel;

constexpr size_t H = 640, ENC = 1024, BLANK = 1024, OUTPUTS = 1030;

typedef std::map<std::string, Test::Tensor> Model;
typedef std::vector<f32>                    Vector;

std::string const lstm = "decoder.prediction.dec_rnn.lstm.";

Model createModel(std::function<f32()> const& weight) {
    Model model;
    auto  add = [&](std::string const& name, std::vector<size_t> const& shape) {
        Test::Tensor& tensor = model[name];
        tensor.shape         = shape;
        tensor.values.resize(shape.size() == 2ul ? shape[0] * shape[1] : shape[0]);
        std::generate(tensor.values.begin(), tensor.values.end(), weight);
    };
    add("decoder.prediction.embed.weight", {BLANK + 1, H});
    for (std::string layer : {"l0", "l1"}) {
        add(lstm + "weight_ih_" + layer, {4 * H, H});
        add(lstm + "weight_hh_" + layer, {4 * H, H});
        add(lstm + "bias_ih_" + layer, {4 * H});
        add(lstm + "bias_hh_" + layer, {4 * H});
    }
    add("joint.pred.weight", {H, H});
    add("joint.pred.bias", {H});
    add("joint.enc.weight", {H, ENC});
    add("joint.enc.bias", {H});
    add("joint.joint_net.2.weight", {OUTPUTS, H});
    add("joint.joint_net.2.bias", {OUTPUTS});
    return model;
}

// All weights are 0, so that `label` and `duration` always win
Model constantModel(size_t label, size_t duration) {
    Model model                                                  = createModel([] { return 0.0f; });
    model["joint.joint_net.2.bias"].values[label]                = 1.0f;
    model["joint.joint_net.2.bias"].values[BLANK + 1 + duration] = 1.0f;
    return model;
}

// Random weights. Only 11 labels and blank can win, so that rounding errors of the kernel rarely change the best label.
Model randomModel() {
    std::mt19937 generator(1);
    Model        model = createModel([&] { return generator() / 4294967296.0f * 0.2f - 0.1f; });
    for (f32& x : model["decoder.prediction.embed.weight"].values) {
        x *= 10;
    }
    Vector& bias = model["joint.joint_net.2.bias"].values;
    for (size_t label = 0ul; label < BLANK; ++label) {
        if (label % 100 != 7) {
            bias[label] = -1000.0f;
        }
    }
    return model;
}

// Greedy TDT search as in NeMo, straightforward in single precision
class Reference {
public:
    Reference(Model const& model)
            : model_(model) {}

    struct Result {
        std::vector<std::pair<u32, u32>> labels;
        size_t                           nCertain;  // Labels before the first decision that rounding errors can change
        bool                             certain;   // Whether there is no such decision
    };

    Result decode(Vector const& encoder) const {
        std::vector<std::pair<u32, u32>> labels;
        size_t                           nCertain = 0ul;
        bool                             certain  = true;
        State                            state{Vector(H), Vector(H), Vector(H), Vector(H)};
        Vector                           prediction = predict(state, BLANK);
        size_t const                     nFrames    = encoder.size() / ENC;
        for (size_t t = 0ul, inFrame = 0ul; t < nFrames;) {
            Vector hidden = linear("joint.enc", encoder.data() + t * ENC);
            for (size_t i = 0ul; i < H; ++i) {
                hidden[i] = std::max(hidden[i] + prediction[i], 0.0f);
            }
            Vector const scores   = linear("joint.joint_net.2", hidden.data());
            size_t const label    = std::max_element(scores.begin(), scores.begin() + BLANK + 1) - scores.begin();
            size_t       duration = std::max_element(scores.begin() + BLANK + 1, scores.end()) - scores.begin() - BLANK - 1;
            for (size_t i = 0ul; i < OUTPUTS; ++i) {
                size_t const best = i <= BLANK ? label : BLANK + 1 + duration;
                certain           = certain and (i == best or scores[best] - scores[i] > 0.01f);
            }
            if (label == BLANK) {
                duration = std::max<size_t>(duration, 1ul);
            }
            else {
                labels.emplace_back(label, t);
                nCertain += certain;
                prediction = predict(state, label);
                if (duration == 0ul and ++inFrame == 10ul) {
                    duration = 1ul;
                }
            }
            if (duration > 0ul) {
                inFrame = 0ul;
            }
            t += duration;
        }
        return {labels, nCertain, certain};
    }

private:
    struct State {
        Vector h1, c1, h2, c2;
    };

    Model const& model_;

    void addProduct(Vector& y, std::string const& name, f32 const* x) const {
        Test::Tensor const& w = model_.at(name);
        Math::gemv<f32>(CblasRowMajor, CblasNoTrans, w.shape[0], w.shape[1], 1.0f, w.values.data(), w.shape[1], x, 1, 1.0f, y.data(), 1);
    }

    Vector linear(std::string const& name, f32 const* x) const {
        Vector y = model_.at(name + ".bias").values;
        addProduct(y, name + ".weight", x);
        return y;
    }

    void lstmLayer(std::string const& layer, f32 const* x, Vector& h, Vector& c) const {
        Vector        gates = model_.at(lstm + "bias_ih_" + layer).values;
        Vector const& bias  = model_.at(lstm + "bias_hh_" + layer).values;
        std::transform(gates.begin(), gates.end(), bias.begin(), gates.begin(), std::plus<f32>());
        addProduct(gates, lstm + "weight_ih_" + layer, x);
        addProduct(gates, lstm + "weight_hh_" + layer, h.data());
        auto const sigmoid = [](f32 v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (size_t i = 0ul; i < H; ++i) {
            c[i] = sigmoid(gates[H + i]) * c[i] + sigmoid(gates[i]) * std::tanh(gates[2 * H + i]);
            h[i] = sigmoid(gates[3 * H + i]) * std::tanh(c[i]);
        }
    }

    Vector predict(State& s, size_t label) const {
        lstmLayer("l0", model_.at("decoder.prediction.embed.weight").values.data() + label * H, s.h1, s.c1);
        lstmLayer("l1", s.h1.data(), s.h2, s.c2);
        return linear("joint.pred", s.h2.data());
    }
};

Vector randomStates(size_t nFrames, u32 seed) {
    std::mt19937 generator(seed);
    Vector       states(nFrames * ENC);
    std::generate(states.begin(), states.end(), [&] { return generator() / 4294967296.0f * 2.0f - 1.0f; });
    return states;
}

CudaSearchKernel::Chunk chunk(Vector const& states) {
    return {Test::DeviceTensor(states).view(), states.size() / ENC};
}

std::string toString(std::vector<std::pair<u32, u32>> const& labels) {
    std::string text;
    for (auto const& [id, frame] : labels) {
        text += std::to_string(id) + ":" + std::to_string(frame) + " ";
    }
    return text;
}

std::string toString(CudaSearchKernel::Result const& result) {
    std::vector<std::pair<u32, u32>> labels;
    for (auto const& label : result.labels) {
        labels.emplace_back(label.id, label.frame);
    }
    return toString(labels);
}

}  // namespace

class TestParakeetTdtV2GreedyOfflineV1 : public Test::Fixture {
protected:
    Test::Directory directory_;
    std::string     path_ = Core::joinPaths(directory_.path(), "model.safetensors");

    std::unique_ptr<CudaSearchKernel> createKernel(Model const& model, size_t maxSegments, size_t maxSegmentFrames) {
        Test::writeSafetensors(path_, model);
        return Test::expectValue(Search::ParakeetTdtV2GreedyOfflineV1::create(path_, maxSegments, maxSegmentFrames));
    }
};

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, FindsTheLabelsOfTheReference) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Model const                                       model = randomModel();
    Reference const                                   reference(model);
    std::vector<std::vector<CudaSearchKernel::Chunk>> segments;
    std::vector<Reference::Result>                    expected;
    size_t                                            nCertain = 0ul;
    // More segments than fit into one tile of the matrix products, with different lengths including 0
    for (size_t i = 0ul; i < 150ul; ++i) {
        Vector const states = randomStates(i % 8, i);
        expected.push_back(reference.decode(states));
        nCertain += expected.back().nCertain;
        segments.emplace_back();
        if (not states.empty()) {
            segments.back().push_back(chunk(states));
        }
    }
    EXPECT_GT(nCertain, size_t(1000));
    auto       kernel = createKernel(model, segments.size(), 7);
    auto const check  = [](Reference::Result const& expected, CudaSearchKernel::Result result) {
        if (expected.certain) {
            EXPECT_EQ(expected.labels.size(), result.labels.size());
        }
        EXPECT_GE(result.labels.size(), expected.nCertain);
        result.labels.resize(expected.nCertain);
        EXPECT_EQ(toString({expected.labels.begin(), expected.labels.begin() + expected.nCertain}), toString(result));
    };
    // Twice, since nothing may be left over from the last batch
    for (int run = 0; run < 2; ++run) {
        auto const results = Test::expectValue(kernel->decode(segments));
        EXPECT_EQ(segments.size(), results.size());
        for (size_t i = 0ul; i < results.size(); ++i) {
            check(expected[i], results[i]);
        }
    }
    check(expected[7], Test::expectValue(kernel->decode({segments[7]})).front());
}

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, ResultDoesNotDependOnChunksAndMemory) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Vector const states   = randomStates(9, 1);
    auto         kernel   = createKernel(randomModel(), 3, 9);
    auto const   expected = toString(Test::expectValue(kernel->decode({{chunk(states)}})).front());
    EXPECT_FALSE(expected.empty());
    auto const             part = [&](size_t begin, size_t end) { return Vector(states.begin() + begin * ENC, states.begin() + end * ENC); };
    std::shared_ptr<f32[]> host(new f32[states.size()]);
    std::copy(states.begin(), states.end(), host.get());
    Vector shifted = states;
    shifted.insert(shifted.begin(), 0.0f);

    // Allocated in another order than used, since chunks that are next to each other in memory can hide wrong offsets
    auto const third = chunk(part(5, 9)), second = chunk(part(4, 5)), first = chunk(part(0, 4));

    auto const results = Test::expectValue(kernel->decode({
            {first, second, third},
            {{Nn::DataView(std::shared_ptr<f32 const[]>(host), states.size()), 9}},
            {{Nn::DataView(Test::DeviceTensor(shifted).view(), states.size(), 1), 9}},  // Not aligned
    }));
    for (auto const& result : results) {
        EXPECT_EQ(expected, toString(result));
    }
}

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, LimitsLabelsPerFrame) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto                             kernel = createKernel(constantModel(3, 0), 1, 2);
    std::vector<std::pair<u32, u32>> expected(10, {3, 0});
    expected.insert(expected.end(), 10, {3, 1});
    EXPECT_EQ(toString(expected), toString(Test::expectValue(kernel->decode({{chunk(Vector(2 * ENC))}})).front()));
}

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, SkipsFramesByDuration) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto kernel = createKernel(constantModel(3, 4), 1, 9);
    EXPECT_EQ(std::string("3:0 3:4 3:8 "), toString(Test::expectValue(kernel->decode({{chunk(Vector(9 * ENC))}})).front()));
}

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, BlankWithoutDurationEnds) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto kernel = createKernel(constantModel(BLANK, 0), 1, 5);
    EXPECT_EQ(std::string(), toString(Test::expectValue(kernel->decode({{chunk(Vector(5 * ENC))}})).front()));
}

TEST_F(Search, TestParakeetTdtV2GreedyOfflineV1, RejectsOtherModelsAndSizes) {
    using Core::StatusCode;
    using Search::ParakeetTdtV2GreedyOfflineV1::create;
    Model model = constantModel(0, 0);
    Test::writeSafetensors(path_, model);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 70000)) == StatusCode::InvalidArgument);
    EXPECT_TRUE(Test::errorCode(create(path_, 10000, 1000)) == StatusCode::InvalidArgument);
    // Output layer of a model with other labels
    model["joint.joint_net.2.weight"] = {{8198, H}, Vector(8198 * H)};
    Test::writeSafetensors(path_, model);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 1)) == StatusCode::InvalidArgument);
}
