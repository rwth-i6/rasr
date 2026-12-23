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
#include <Search/CudaSearch/Kernels/Qwen3Asr06BGreedyEnOfflineV1/Kernel.hh>
#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/SafetensorsFile.hh>
#include <Test/UnitTest.hh>

namespace {

using Search::CudaSearchKernel;

constexpr size_t HIDDEN = 1024, FEED_FORWARD = 3072, VOCAB = 151936, LAYERS = 28, HEADS = 16, KEY_HEADS = 8, DIM = 128;
constexpr u32    END[]      = {151643, 151645};
constexpr size_t MAX_LABELS = 250;

// Labels before and after the frames
std::vector<u32> const prefix = {151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669}, suffix = {151670, 151645, 198, 151644, 77091, 198, 11528, 6364, 151704};

typedef std::map<std::string, Test::Tensor> Model;
typedef std::vector<f32>                    Vector;
typedef std::vector<u32>                    Labels;

std::string layerName(size_t layer) {
    return "layers." + std::to_string(layer) + ".";
}

// Weights that are 0, with which the model only consists of the embedding, its normalization and the output layer
Model createModel() {
    Model model;
    auto  add = [&](std::string const& name, std::vector<size_t> const& shape) { model[name + ".weight"] = {shape, {}}; };
    for (size_t i = 0ul; i < LAYERS; ++i) {
        std::string const layer = layerName(i);
        add(layer + "self_attn.q_proj", {HEADS * DIM, HIDDEN});
        add(layer + "self_attn.k_proj", {KEY_HEADS * DIM, HIDDEN});
        add(layer + "self_attn.v_proj", {KEY_HEADS * DIM, HIDDEN});
        add(layer + "self_attn.o_proj", {HIDDEN, HEADS * DIM});
        add(layer + "self_attn.q_norm", {DIM});
        add(layer + "self_attn.k_norm", {DIM});
        add(layer + "input_layernorm", {HIDDEN});
        add(layer + "post_attention_layernorm", {HIDDEN});
        add(layer + "mlp.gate_proj", {FEED_FORWARD, HIDDEN});
        add(layer + "mlp.up_proj", {FEED_FORWARD, HIDDEN});
        add(layer + "mlp.down_proj", {HIDDEN, FEED_FORWARD});
    }
    model["embed_tokens.weight"] = {{VOCAB, HIDDEN}, Vector(VOCAB * HIDDEN)};
    model["norm.weight"]         = {{HIDDEN}, Vector(HIDDEN, 1.0f)};
    return model;
}

// Finds `labels` for every segment, and then the last one of them again and again
Model sequenceModel(Labels labels) {
    Model   model     = createModel();
    Vector& embedding = model["embed_tokens.weight"].values;
    labels.insert(labels.begin(), suffix.back());
    // Row i is scale^i * (e_i + e_(i+1)), so that its product with row i + 1 is larger than the ones with i and i - 1
    f32 scale = 1.0f;
    for (size_t i = 0ul; i < labels.size(); ++i, scale *= 4.0f) {
        embedding[labels[i] * HIDDEN + i] = embedding[labels[i] * HIDDEN + i + 1] = scale;
    }
    return model;
}

/*
 * The frames tell which label follows: the query of `labels[i]` only fits the key of frame `frames[i]`, whose value is
 * `labels[i + 1]`. Uses one head of one layer, and only values that are hardly changed by the rotary embedding.
 * Values from 0 on of a state are the query, from 128 on identify the label, from 256 on are the key.
 */
constexpr size_t FIRST_KEY = 45ul;

Model linkedModel(Labels const& labels) {
    size_t const layer = 19ul, head = 5ul, keyHead = head / (HEADS / KEY_HEADS);
    Model        model     = createModel();
    Vector&      embedding = model["embed_tokens.weight"].values;
    for (size_t i = 0ul; i < labels.size(); ++i) {
        embedding[labels[i] * HIDDEN + DIM + i] = 1.0f;
        if (i + 1 < labels.size()) {
            embedding[labels[i] * HIDDEN + FIRST_KEY + i] = 1.0f;
        }
    }
    std::string const attention = layerName(layer) + "self_attn.";
    auto const        values    = [&](std::string const& name) -> Vector& {
        Test::Tensor& tensor = model[name + ".weight"];
        tensor.values.resize(tensor.shape[0] * (tensor.shape.size() == 2ul ? tensor.shape[1] : 1ul));
        return tensor.values;
    };
    values(layerName(layer) + "input_layernorm").assign(HIDDEN, 1.0f);
    values(attention + "q_norm").assign(DIM, 1.0f);
    values(attention + "k_norm").assign(DIM, 1.0f);
    for (size_t i = 0ul; i < DIM; ++i) {
        values(attention + "q_proj")[(head * DIM + i) * HIDDEN + i]              = 1.0f;
        values(attention + "k_proj")[(keyHead * DIM + i) * HIDDEN + 2 * DIM + i] = 1.0f;
        values(attention + "v_proj")[(keyHead * DIM + i) * HIDDEN + DIM + i]     = 1.0f;
        // Much larger than the embedding of the current label
        values(attention + "o_proj")[(DIM + i) * HEADS * DIM + head * DIM + i] = 100.0f;
    }
    return model;
}

// Encoder states for `linkedModel`
Vector linkedStates(std::vector<size_t> const& frames, size_t nFrames) {
    Vector states(nFrames * HIDDEN);
    for (size_t i = 0ul; i < frames.size(); ++i) {
        states[frames[i] * HIDDEN + DIM + i + 1]             = 1.0f;
        states[frames[i] * HIDDEN + 2 * DIM + FIRST_KEY + i] = 1.0f;
    }
    return states;
}

// Random weights in some of the layers, the others don't change the state. Only few labels can win, so that rounding errors of
// the kernel rarely change the best label.
Model randomModel() {
    std::mt19937 generator(1);
    Model        model  = createModel();
    auto const   random = [&] { return generator() / 4294967296.0f * 0.2f; };
    for (size_t i : {0ul, 13ul, LAYERS - 1}) {
        for (auto& [name, tensor] : model) {
            if (name.starts_with(layerName(i))) {
                bool const norm = tensor.shape.size() == 1ul;
                tensor.values.resize(tensor.shape[0] * (norm ? 1ul : tensor.shape[1]));
                std::generate(tensor.values.begin(), tensor.values.end(), [&] { return random() + (norm ? 0.9f : -0.1f); });
            }
        }
    }
    Vector& embedding = model["embed_tokens.weight"].values;
    for (size_t label = 0ul; label < VOCAB; ++label) {
        if (std::ranges::contains(END, label) or label % 15000 == 7 or std::ranges::contains(prefix, label) or std::ranges::contains(suffix, label)) {
            std::generate_n(embedding.begin() + label * HIDDEN, HIDDEN, [&] { return random() - 0.1f; });
        }
    }
    return model;
}

// Greedy search as in transformers, straightforward in single precision
class Reference {
public:
    Reference(Model const& model)
            : model_(model) {}

    // Labels before the first decision that rounding errors can change, at most `maxLabels`. `finished` is set if the end
    // was found.
    Labels decode(Vector const& encoder, size_t maxLabels, bool& finished) const {
        std::vector<Memory> memory(LAYERS);
        size_t              position  = 0ul;
        Vector const&       embedding = model_.at("embed_tokens.weight").values;
        auto const          stepLabel = [&](u32 label) {
            return step(Vector(embedding.begin() + label * HIDDEN, embedding.begin() + (label + 1) * HIDDEN), position++, memory);
        };
        Vector output;
        for (u32 label : prefix) {
            stepLabel(label);
        }
        for (size_t begin = 0ul; begin < encoder.size(); begin += HIDDEN) {
            step(Vector(encoder.begin() + begin, encoder.begin() + begin + HIDDEN), position++, memory);
        }
        for (u32 label : suffix) {
            output = stepLabel(label);
        }
        Labels labels;
        finished = false;
        while (labels.size() < maxLabels) {
            Vector const scores = linear("embed_tokens", output.data());
            size_t const best   = std::max_element(scores.begin(), scores.end()) - scores.begin();
            for (size_t i = 0ul; i < VOCAB; ++i) {
                if (i != best and scores[best] - scores[i] < 0.2f) {
                    return labels;
                }
            }
            if (std::ranges::contains(END, best)) {
                finished = true;
                return labels;
            }
            labels.push_back(best);
            output = stepLabel(best);
        }
        return labels;
    }

private:
    struct Memory {
        Vector keys, values;
    };

    Model const& model_;

    static void append(Vector& x, Vector const& y) {
        x.insert(x.end(), y.begin(), y.end());
    }

    static void add(Vector& x, Vector const& y) {
        std::transform(x.begin(), x.end(), y.begin(), x.begin(), std::plus<f32>());
    }

    Vector linear(std::string const& name, f32 const* x) const {
        Test::Tensor const& w = model_.at(name + ".weight");
        Vector              y(w.shape[0]);
        Math::gemv<f32>(CblasRowMajor, CblasNoTrans, w.shape[0], w.shape[1], 1.0f, w.values.data(), w.shape[1], x, 1, 0.0f, y.data(), 1);
        return y;
    }

    // Each part of the size of the weights is normalized on its own
    Vector normalizeHeads(std::string const& name, Vector x) const {
        Vector const& w = model_.at(name + ".weight").values;
        for (size_t begin = 0ul; begin < x.size(); begin += w.size()) {
            f32 sum = 0.0f;
            for (size_t i = 0ul; i < w.size(); ++i) {
                sum += x[begin + i] * x[begin + i];
            }
            for (size_t i = 0ul; i < w.size(); ++i) {
                x[begin + i] *= w[i] / std::sqrt(sum / w.size() + 1e-6f);
            }
        }
        return x;
    }

    static void rotate(Vector& x, size_t position) {
        for (size_t begin = 0ul; begin < x.size(); begin += DIM) {
            for (size_t i = 0ul; i < DIM / 2; ++i) {
                f32 const angle = position / std::pow(1000000.0f, 2.0f * i / DIM);
                f32&      a     = x[begin + i];
                f32&      b     = x[begin + i + DIM / 2];
                f32 const c     = a * std::cos(angle) - b * std::sin(angle);
                b               = b * std::cos(angle) + a * std::sin(angle);
                a               = c;
            }
        }
    }

    // Two consecutive heads of the query use the same keys and values
    static Vector attend(Vector const& query, Memory const& memory) {
        size_t const rowSize = KEY_HEADS * DIM, nPositions = memory.keys.size() / rowSize;
        Vector       result(HEADS * DIM);
        for (size_t head = 0ul; head < HEADS; ++head) {
            size_t const offset = head / (HEADS / KEY_HEADS) * DIM;
            Vector       weights(nPositions);
            for (size_t t = 0ul; t < nPositions; ++t) {
                f32 const* key = memory.keys.data() + t * rowSize + offset;
                weights[t]     = std::inner_product(key, key + DIM, query.begin() + head * DIM, 0.0f) / std::sqrt(f32(DIM));
            }
            f32 const best  = *std::max_element(weights.begin(), weights.end());
            f32       total = 0.0f;
            for (f32& w : weights) {
                w = std::exp(w - best);
                total += w;
            }
            for (size_t t = 0ul; t < nPositions; ++t) {
                for (size_t i = 0ul; i < DIM; ++i) {
                    result[head * DIM + i] += weights[t] / total * memory.values[t * rowSize + offset + i];
                }
            }
        }
        return result;
    }

    // Returns the normalized output of the last layer
    Vector step(Vector x, size_t position, std::vector<Memory>& memory) const {
        for (size_t i = 0ul; i < LAYERS; ++i) {
            std::string const layer = layerName(i), attention = layer + "self_attn.";
            if (model_.at(layer + "input_layernorm.weight").values.empty()) {
                continue;
            }
            Vector y     = normalizeHeads(layer + "input_layernorm", x);
            Vector query = normalizeHeads(attention + "q_norm", linear(attention + "q_proj", y.data()));
            Vector key   = normalizeHeads(attention + "k_norm", linear(attention + "k_proj", y.data()));
            rotate(query, position);
            rotate(key, position);
            append(memory[i].keys, key);
            append(memory[i].values, linear(attention + "v_proj", y.data()));
            add(x, linear(attention + "o_proj", attend(query, memory[i]).data()));

            y           = normalizeHeads(layer + "post_attention_layernorm", x);
            Vector gate = linear(layer + "mlp.gate_proj", y.data()), hidden = linear(layer + "mlp.up_proj", y.data());
            for (size_t j = 0ul; j < FEED_FORWARD; ++j) {
                hidden[j] *= gate[j] / (1.0f + std::exp(-gate[j]));
            }
            add(x, linear(layer + "mlp.down_proj", hidden.data()));
        }
        return normalizeHeads("norm", x);
    }
};

Vector randomStates(size_t nFrames, u32 seed) {
    std::mt19937 generator(seed);
    Vector       states(nFrames * HIDDEN);
    std::generate(states.begin(), states.end(), [&] { return generator() / 4294967296.0f * 2.0f - 1.0f; });
    return states;
}

CudaSearchKernel::Chunk chunk(Vector const& states) {
    return {Test::DeviceTensor(states).view(), states.size() / HIDDEN};
}

Labels labelsOf(CudaSearchKernel::Result const& result) {
    Labels labels;
    for (auto const& label : result.labels) {
        labels.push_back(label.id);
    }
    return labels;
}

std::string toString(Labels const& labels) {
    std::string text;
    for (u32 label : labels) {
        text += std::to_string(label) + " ";
    }
    return text;
}

}  // namespace

class TestQwen3Asr06BGreedyEnOfflineV1 : public Test::Fixture {
protected:
    Test::Directory directory_;
    std::string     path_ = Core::joinPaths(directory_.path(), "model.safetensors");

    std::unique_ptr<CudaSearchKernel> createKernel(Model const& model, size_t maxSegments, size_t maxSegmentFrames) {
        Test::writeSafetensors(path_, model);
        return Test::expectValue(Search::Qwen3Asr06BGreedyEnOfflineV1::create(path_, maxSegments, maxSegmentFrames));
    }
};

TEST_F(Search, TestQwen3Asr06BGreedyEnOfflineV1, FindsTheLabelsOfTheReference) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Model const                                       model = randomModel();
    Reference const                                   reference(model);
    std::vector<std::vector<CudaSearchKernel::Chunk>> segments;
    std::vector<Labels>                               expected;
    std::vector<bool>                                 finished;
    size_t                                            nLabels = 0ul;
    // Different segments first, with different lengths including 0, then copies of them, so that there are more than the kernel processes at once
    size_t const nDifferent = 12ul;
    for (size_t i = 0ul; i < 300ul; ++i) {
        size_t const j = i % nDifferent;
        if (i < nDifferent) {
            Vector const states = randomStates(j * 13, j);
            bool         end    = true;
            expected.push_back(j == 0ul ? Labels() : reference.decode(states, 20, end));
            finished.push_back(end);
            nLabels += expected.back().size();
            segments.emplace_back();
            if (j > 0ul) {
                segments.back().push_back(chunk(states));
            }
        }
        else {
            segments.push_back(segments[j]);
        }
    }
    EXPECT_GT(nLabels, size_t(20));
    auto       kernel = createKernel(model, segments.size(), 143);
    auto const check  = [&](size_t j, Labels labels) {
        if (finished[j]) {
            EXPECT_EQ(expected[j].size(), labels.size());
        }
        EXPECT_GE(labels.size(), expected[j].size());
        labels.resize(expected[j].size());
        EXPECT_EQ(toString(expected[j]), toString(labels));
    };
    // Twice, since nothing may be left over from the last batch
    for (int run = 0; run < 2; ++run) {
        auto const results = Test::expectValue(kernel->decode(segments));
        EXPECT_EQ(segments.size(), results.size());
        for (size_t i = 0ul; i < results.size(); ++i) {
            check(i % nDifferent, labelsOf(results[i]));
        }
    }
    check(5, labelsOf(Test::expectValue(kernel->decode({segments[5]})).front()));

    // The result doesn't depend on the chunks and the type of memory
    Vector const           states = randomStates(65, 5);
    auto const             part   = [&](size_t begin, size_t end) { return Vector(states.begin() + begin * HIDDEN, states.begin() + end * HIDDEN); };
    std::shared_ptr<f32[]> host(new f32[states.size()]);
    std::copy(states.begin(), states.end(), host.get());
    auto const second = chunk(part(20, 65)), first = chunk(part(0, 20));
    auto const results = Test::expectValue(kernel->decode({{first, second}, {{Nn::DataView(std::shared_ptr<f32 const[]>(host), states.size()), 65}}}));
    check(5, labelsOf(results[0]));
    check(5, labelsOf(results[1]));
}

TEST_F(Search, TestQwen3Asr06BGreedyEnOfflineV1, AttendsToSingleFrames) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Labels const              labels = {suffix.back(), 100, 9000, 151935, 0, 200, 300, END[0]};
    std::vector<size_t> const frames = {99, 3, 64, 0, 98, 31, 32};
    auto                      kernel = createKernel(linkedModel(labels), 1, 100);
    EXPECT_EQ(std::string("100 9000 151935 0 200 300 "), toString(labelsOf(Test::expectValue(kernel->decode({{chunk(linkedStates(frames, 100))}})).front())));
}

TEST_F(Search, TestQwen3Asr06BGreedyEnOfflineV1, StopsAtTheEndLabel) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    for (u32 end : END) {
        auto       kernel = createKernel(sequenceModel({100, 151935, 0, 200, end}), 2, 2);
        auto const result = Test::expectValue(kernel->decode({{chunk(Vector(2 * HIDDEN, 1.0f))}})).front();
        EXPECT_EQ(std::string("100 151935 0 200 "), toString(labelsOf(result)));
        for (size_t i = 0ul; i < result.labels.size(); ++i) {
            EXPECT_EQ(u32(i), result.labels[i].frame);
        }
    }
}

TEST_F(Search, TestQwen3Asr06BGreedyEnOfflineV1, LimitsTheNumberOfLabels) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto       kernel = createKernel(sequenceModel({100, 200}), 1, 1);
    auto const labels = labelsOf(Test::expectValue(kernel->decode({{chunk(Vector(HIDDEN, 1.0f))}})).front());
    EXPECT_EQ(MAX_LABELS, labels.size());
    EXPECT_EQ(100u, labels.front());
    EXPECT_EQ(200u, labels.back());
}

TEST_F(Search, TestQwen3Asr06BGreedyEnOfflineV1, RejectsOtherModelsAndSizes) {
    using Core::StatusCode;
    using Search::Qwen3Asr06BGreedyEnOfflineV1::create;
    Model model;
    model["embed_tokens.weight"] = {{1000, HIDDEN}, {}};
    Test::writeSafetensors(path_, model);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 1)) == StatusCode::InvalidArgument);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 10000)) == StatusCode::InvalidArgument);
}
