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
#include <Search/CudaSearch/Kernels/CohereTranscribe2GreedyEnOfflineV1/Kernel.hh>
#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/SafetensorsFile.hh>
#include <Test/UnitTest.hh>

namespace {

using Search::CudaSearchKernel;

constexpr size_t HIDDEN = 1024, ENC = 1280, FEED_FORWARD = 3072, VOCAB = 16384, LAYERS = 8, HEADS = 8, DIM = 128;
constexpr u32    END        = 3;
constexpr size_t MAX_LABELS = 250;

std::vector<u32> const prompt = {13764, 7, 4, 5, 221, 62};

typedef std::map<std::string, Test::Tensor> Model;
typedef std::vector<f32>                    Vector;
typedef std::vector<u32>                    Labels;

std::string layerName(size_t layer) {
    return "decoder.layers." + std::to_string(layer) + ".";
}

// Weights that are 0, with which the decoder only consists of the embedding, its normalization and the output layer
Model createModel() {
    Model model;
    auto  add = [&](std::string const& name, std::vector<size_t> const& shape, f32 value) {
        model[name + ".weight"] = {shape, Vector(shape.size() == 2ul ? shape[0] * shape[1] : shape[0], value)};
    };
    add("multi_modal_projector.linear", {HIDDEN, ENC}, 0.0f);
    add("decoder.embed_tokens", {VOCAB, HIDDEN}, 0.0f);
    add("decoder.norm", {HIDDEN}, 1.0f);
    for (size_t i = 0ul; i < LAYERS; ++i) {
        std::string const layer = layerName(i);
        for (std::string attention : {"self_attn.", "encoder_attn."}) {
            size_t const keyDim = attention == "self_attn." ? HIDDEN / 2 : HIDDEN;
            add(layer + attention + "q_proj", {HIDDEN, HIDDEN}, 0.0f);
            add(layer + attention + "k_proj", {keyDim, HIDDEN}, 0.0f);
            add(layer + attention + "v_proj", {keyDim, HIDDEN}, 0.0f);
            add(layer + attention + "o_proj", {HIDDEN, HIDDEN}, 0.0f);
            add(layer + attention + "q_norm", {DIM}, 1.0f);
            add(layer + attention + "k_norm", {DIM}, 1.0f);
        }
        for (std::string norm : {"input_layernorm", "post_attention_layernorm", "final_layernorm"}) {
            add(layer + norm, {HIDDEN}, 1.0f);
        }
        add(layer + "mlp.gate_proj", {FEED_FORWARD, HIDDEN}, 0.0f);
        add(layer + "mlp.up_proj", {FEED_FORWARD, HIDDEN}, 0.0f);
        add(layer + "mlp.down_proj", {HIDDEN, FEED_FORWARD}, 0.0f);
    }
    return model;
}

// Finds `labels` for every segment, and then the last one of them again and again
Model sequenceModel(Labels labels) {
    Model   model     = createModel();
    Vector& embedding = model["decoder.embed_tokens.weight"].values;
    labels.insert(labels.begin(), prompt.back());
    // Row i is scale^i * (e_i + e_(i+1)), so that its product with row i + 1 is larger than the ones with i and i - 1
    f32 scale = 1.0f;
    for (size_t i = 0ul; i < labels.size(); ++i, scale *= 4.0f) {
        embedding[labels[i] * HIDDEN + i] = embedding[labels[i] * HIDDEN + i + 1] = scale;
    }
    return model;
}

/*
 * The frames tell which label follows: the query of `labels[i]` only fits the key of frame `frames[i]`, whose value is
 * `labels[i + 1]`. Uses one head of the cross attention of one layer, `frames` must be below 128.
 * Values 0 to 127 of the embedding are the query of the label, values 128 to 255 identify it.
 */
Model linkedModel(Labels const& labels, std::vector<size_t> const& frames) {
    size_t const layer = 5ul, head = 2ul;
    Model        model = createModel();
    for (size_t i = 0ul; i < LAYERS; ++i) {
        model[layerName(i) + "encoder_attn.k_norm.weight"].values.assign(DIM, i == layer ? 1.0f : 0.0f);
    }
    std::string const attention = layerName(layer) + "encoder_attn.";
    Vector&           embedding = model["decoder.embed_tokens.weight"].values;
    for (size_t i = 0ul; i < labels.size(); ++i) {
        embedding[labels[i] * HIDDEN + DIM + i] = 1.0f;
        if (i < frames.size()) {
            embedding[labels[i] * HIDDEN + frames[i]] = 1.0f;
        }
    }
    for (size_t i = 0ul; i < 2 * DIM; ++i) {
        model["multi_modal_projector.linear.weight"].values[i * ENC + i] = 1.0f;
    }
    for (size_t i = 0ul; i < DIM; ++i) {
        size_t const row                                                  = head * DIM + i;
        model[attention + "q_proj.weight"].values[row * HIDDEN + i]       = 1.0f;
        model[attention + "k_proj.weight"].values[row * HIDDEN + i]       = 1.0f;
        model[attention + "v_proj.weight"].values[row * HIDDEN + DIM + i] = 1.0f;
        // Much larger than the embedding of the current label
        model[attention + "o_proj.weight"].values[(DIM + i) * HIDDEN + row] = 100.0f;
    }
    return model;
}

// Encoder states for `linkedModel`
Vector linkedStates(std::vector<size_t> const& frames, size_t nFrames) {
    Vector states(nFrames * ENC);
    for (size_t t = 0ul; t < nFrames; ++t) {
        states[t * ENC + t] = 1.0f;
    }
    for (size_t i = 0ul; i < frames.size(); ++i) {
        states[frames[i] * ENC + DIM + i + 1] = 1.0f;
    }
    return states;
}

// Random weights. Only 12 labels can win, so that rounding errors of the kernel rarely change the best label.
Model randomModel() {
    std::mt19937 generator(1);
    Model        model = createModel();
    for (auto& [name, tensor] : model) {
        bool const norm = tensor.shape.size() == 1ul;
        std::generate(tensor.values.begin(), tensor.values.end(), [&] { return generator() / 4294967296.0f * 0.2f - (norm ? -0.9f : 0.1f); });
    }
    Vector& embedding = model["decoder.embed_tokens.weight"].values;
    for (size_t label = 0ul; label < VOCAB; ++label) {
        if (label != END and label % 1500 != 7 and std::find(prompt.begin(), prompt.end(), label) == prompt.end()) {
            std::fill_n(embedding.begin() + label * HIDDEN, HIDDEN, 0.0f);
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
        size_t const        nFrames = encoder.size() / ENC;
        std::vector<Memory> cross(LAYERS), self(LAYERS);
        for (size_t t = 0ul; t < nFrames; ++t) {
            Vector const state = linear("multi_modal_projector.linear", encoder.data() + t * ENC);
            for (size_t i = 0ul; i < LAYERS; ++i) {
                std::string const name = layerName(i) + "encoder_attn.";
                append(cross[i].keys, normalizeHeads(name + "k_norm", linear(name + "k_proj", state.data())));
                append(cross[i].values, linear(name + "v_proj", state.data()));
            }
        }
        Labels labels;
        finished = false;
        for (size_t position = 0ul; labels.size() < maxLabels; ++position) {
            u32 const    label     = position < prompt.size() ? prompt[position] : labels.back();
            f32 const*   embedding = model_.at("decoder.embed_tokens.weight").values.data() + label * HIDDEN;
            Vector const scores    = linear("decoder.embed_tokens", step(Vector(embedding, embedding + HIDDEN), position, self, cross).data());
            if (position + 1 < prompt.size()) {
                continue;
            }
            size_t const best = std::max_element(scores.begin(), scores.end()) - scores.begin();
            for (size_t i = 0ul; i < VOCAB; ++i) {
                if (i != best and scores[best] - scores[i] < 0.2f) {
                    return labels;
                }
            }
            if (best == END) {
                finished = true;
                return labels;
            }
            labels.push_back(best);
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
                x[begin + i] *= w[i] / std::sqrt(sum / w.size() + 2.44140625e-10f);
            }
        }
        return x;
    }

    static void rotate(Vector& x, size_t position) {
        for (size_t begin = 0ul; begin < x.size(); begin += DIM) {
            for (size_t i = 0ul; i < DIM / 2; ++i) {
                f32 const angle = position / std::pow(10000.0f, 2.0f * i / DIM);
                f32&      a     = x[begin + i];
                f32&      b     = x[begin + i + DIM / 2];
                f32 const c     = a * std::cos(angle) - b * std::sin(angle);
                b               = b * std::cos(angle) + a * std::sin(angle);
                a               = c;
            }
        }
    }

    // `queriesPerKey` consecutive heads of the query use the same keys and values
    static Vector attend(Vector const& query, Memory const& memory, size_t queriesPerKey) {
        size_t const rowSize = HIDDEN / queriesPerKey, nFrames = memory.keys.size() / rowSize;
        Vector       result(HIDDEN);
        for (size_t head = 0ul; head < HEADS; ++head) {
            size_t const offset = head / queriesPerKey * DIM;
            Vector       weights(nFrames);
            for (size_t t = 0ul; t < nFrames; ++t) {
                f32 const* key = memory.keys.data() + t * rowSize + offset;
                weights[t]     = std::inner_product(key, key + DIM, query.begin() + head * DIM, 0.0f) / std::sqrt(f32(DIM));
            }
            f32 const best  = *std::max_element(weights.begin(), weights.end());
            f32       total = 0.0f;
            for (f32& w : weights) {
                w = std::exp(w - best);
                total += w;
            }
            for (size_t t = 0ul; t < nFrames; ++t) {
                for (size_t i = 0ul; i < DIM; ++i) {
                    result[head * DIM + i] += weights[t] / total * memory.values[t * rowSize + offset + i];
                }
            }
        }
        return result;
    }

    // Returns the normalized output of the last layer
    Vector step(Vector x, size_t position, std::vector<Memory>& self, std::vector<Memory> const& cross) const {
        for (size_t i = 0ul; i < LAYERS; ++i) {
            std::string const layer = layerName(i), selfName = layer + "self_attn.", crossName = layer + "encoder_attn.";
            Vector            y     = normalizeHeads(layer + "input_layernorm", x);
            Vector            query = normalizeHeads(selfName + "q_norm", linear(selfName + "q_proj", y.data()));
            Vector            key   = normalizeHeads(selfName + "k_norm", linear(selfName + "k_proj", y.data()));
            rotate(query, position);
            rotate(key, position);
            append(self[i].keys, key);
            append(self[i].values, linear(selfName + "v_proj", y.data()));
            add(x, linear(selfName + "o_proj", attend(query, self[i], 2).data()));

            y     = normalizeHeads(layer + "post_attention_layernorm", x);
            query = normalizeHeads(crossName + "q_norm", linear(crossName + "q_proj", y.data()));
            add(x, linear(crossName + "o_proj", attend(query, cross[i], 1).data()));

            y           = normalizeHeads(layer + "final_layernorm", x);
            Vector gate = linear(layer + "mlp.gate_proj", y.data()), hidden = linear(layer + "mlp.up_proj", y.data());
            for (size_t j = 0ul; j < FEED_FORWARD; ++j) {
                hidden[j] *= gate[j] / (1.0f + std::exp(-gate[j]));
            }
            add(x, linear(layer + "mlp.down_proj", hidden.data()));
        }
        return normalizeHeads("decoder.norm", x);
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

class TestCohereTranscribe2GreedyEnOfflineV1 : public Test::Fixture {
protected:
    Test::Directory directory_;
    std::string     path_ = Core::joinPaths(directory_.path(), "model.safetensors");

    std::unique_ptr<CudaSearchKernel> createKernel(Model const& model, size_t maxSegments, size_t maxSegmentFrames) {
        Test::writeSafetensors(path_, model);
        return Test::expectValue(Search::CohereTranscribe2GreedyEnOfflineV1::create(path_, maxSegments, maxSegmentFrames));
    }
};

TEST_F(Search, TestCohereTranscribe2GreedyEnOfflineV1, FindsTheLabelsOfTheReference) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Model const                                       model = randomModel();
    Reference const                                   reference(model);
    std::vector<std::vector<CudaSearchKernel::Chunk>> segments;
    std::vector<Labels>                               expected;
    std::vector<bool>                                 finished;
    size_t                                            nLabels = 0ul;
    // Different segments first, with different lengths including 0, then copies of them to fill more than one tile
    size_t const nDifferent = 12ul;
    for (size_t i = 0ul; i < 150ul; ++i) {
        size_t const j = i % nDifferent;
        if (i < nDifferent) {
            Vector const states = randomStates(j * 7, j);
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
    EXPECT_GT(nLabels, size_t(30));
    auto       kernel = createKernel(model, segments.size(), 77);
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
    Vector const           states = randomStates(35, 5);
    auto const             part   = [&](size_t begin, size_t end) { return Vector(states.begin() + begin * ENC, states.begin() + end * ENC); };
    std::shared_ptr<f32[]> host(new f32[states.size()]);
    std::copy(states.begin(), states.end(), host.get());
    auto const second = chunk(part(20, 35)), first = chunk(part(0, 20));
    auto const results = Test::expectValue(kernel->decode({{first, second}, {{Nn::DataView(std::shared_ptr<f32 const[]>(host), states.size()), 35}}}));
    check(5, labelsOf(results[0]));
    check(5, labelsOf(results[1]));
}

TEST_F(Search, TestCohereTranscribe2GreedyEnOfflineV1, AttendsToSingleFrames) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    Labels const              labels = {prompt.back(), 100, 9000, 16383, 0, 200, 300, END};
    std::vector<size_t> const frames = {99, 3, 64, 0, 98, 31, 32};
    auto                      kernel = createKernel(linkedModel(labels, frames), 1, 100);
    EXPECT_EQ(std::string("100 9000 16383 0 200 300 "), toString(labelsOf(Test::expectValue(kernel->decode({{chunk(linkedStates(frames, 100))}})).front())));
}

TEST_F(Search, TestCohereTranscribe2GreedyEnOfflineV1, StopsAtTheEndLabel) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto       kernel = createKernel(sequenceModel({100, 16383, 0, 200, END}), 2, 2);
    auto const result = Test::expectValue(kernel->decode({{chunk(Vector(2 * ENC, 1.0f))}})).front();
    EXPECT_EQ(std::string("100 16383 0 200 "), toString(labelsOf(result)));
    for (size_t i = 0ul; i < result.labels.size(); ++i) {
        EXPECT_EQ(u32(i), result.labels[i].frame);
    }
}

TEST_F(Search, TestCohereTranscribe2GreedyEnOfflineV1, LimitsTheNumberOfLabels) {
    if (not Test::hasCudaDevice()) {
        return;
    }
    auto       kernel = createKernel(sequenceModel({100, 200}), 1, 1);
    auto const labels = labelsOf(Test::expectValue(kernel->decode({{chunk(Vector(ENC, 1.0f))}})).front());
    EXPECT_EQ(MAX_LABELS, labels.size());
    EXPECT_EQ(100u, labels.front());
    EXPECT_EQ(200u, labels.back());
}

TEST_F(Search, TestCohereTranscribe2GreedyEnOfflineV1, RejectsOtherModelsAndSizes) {
    using Core::StatusCode;
    using Search::CohereTranscribe2GreedyEnOfflineV1::create;
    Model model;
    model["decoder.embed_tokens.weight"] = {{1000, HIDDEN}, Vector(1000 * HIDDEN)};
    Test::writeSafetensors(path_, model);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 1)) == StatusCode::InvalidArgument);
    EXPECT_TRUE(Test::errorCode(create(path_, 1, 10000)) == StatusCode::InvalidArgument);
}
