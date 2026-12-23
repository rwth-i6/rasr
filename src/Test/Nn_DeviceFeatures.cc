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
#include <pybind11/pybind11.h>

#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include <Nn/LabelScorer/LabelScorerFactory.hh>
#include <Nn/Module.hh>
#include <Onnx/Module.hh>
#include <Onnx/OnnxEncoder.hh>

#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/OnnxModels.hh>
#include <Test/UnitTest.hh>

namespace py = pybind11;

namespace {

size_t const           nFrames     = 3ul;
size_t const           featureSize = 3ul;
std::vector<f32> const features    = {1, 2, 3, 10, 20, 30, 100, 200, 300};

Nn::DataView hostFeatures() {
    std::shared_ptr<f32[]> data(new f32[features.size()]);
    std::copy(features.begin(), features.end(), data.get());
    return Nn::DataView(data, features.size());
}

Nn::DataView frame(Nn::DataView const& view, size_t t) {
    return Nn::DataView(view, featureSize, t * featureSize);
}

/*
 * Runs label scorers with models of data/onnx/label_scorers.py, which documents their scores, on features in host or
 * device memory. The result are the scores of the initial context and of its extension by label 2, as
 * "<score> <score> <score> | <score> <score> <score>".
 */
class DeviceFeaturesTest : public Test::ConfigurableFixture {
public:
    virtual void setUp() {
        setParameter("*.channel", "nil");
        setParameter("*.error.channel", "stderr");
        Onnx::Module::instance();  // Registers the encoders
    }

protected:
    // Configures the label scorer with models of the given kind, returns false if the test can't run
    bool useModels(std::string const& kind, std::string const& executionProvider = "cuda") {
        if (not ::Test::hasCudaDevice() or not ::Test::canWriteOnnxModels()) {
            return false;
        }
        setParameter("*.execution-provider-type", executionProvider);
        py::gil_scoped_acquire gil;
        py::dict               script = py::module_::import("runpy").attr("run_path")(Test::dataFile("onnx/label_scorers.py"));
        py::dict               models = script["write_models"](kind, directory_.path());
        for (auto const& [name, value] : models) {
            setParameter("*.label-scorer." + name.cast<std::string>(), value.cast<std::string>());
        }
        return true;
    }

    Core::Ref<Nn::LabelScorer> createLabelScorer() {
        return Nn::Module::instance().labelScorerFactory().createLabelScorer(select("label-scorer"), modelCache_);
    }

    static std::string scores(Nn::LabelScorer& scorer) {
        auto context = ::Test::expectValue(scorer.getInitialScoringContext());
        auto result  = scores(scorer, context) + " | ";
        context      = ::Test::expectValue(scorer.extendedScoringContext(context, 2, Nn::TransitionType::INITIAL_LABEL));
        return result + scores(scorer, context);
    }

    // Runs one segment, `addFeatures` passes the features
    static std::string run(Nn::LabelScorer& scorer, std::function<Core::Status(Nn::LabelScorer&)> const& addFeatures) {
        scorer.reset();
        CPPUNIT_ASSERT(addFeatures(scorer).ok());
        CPPUNIT_ASSERT(scorer.signalNoMoreFeatures().ok());
        return scores(scorer);
    }

    static std::string run(Nn::LabelScorer& scorer, Nn::DataView const& view) {
        return run(scorer, [&view](Nn::LabelScorer& labelScorer) { return labelScorer.addInputs(view, nFrames); });
    }

    // Host and device features must give the same scores, without copying the device features to the host
    void expectScoresWithoutHostCopy(std::string const& kind, std::string const& expected) {
        if (not useModels(kind)) {
            return;
        }
        auto scorer = createLabelScorer();
        EXPECT_EQ(run(*scorer, hostFeatures()), expected);

        ::Test::DeviceTensor tensor(features);
        Nn::DataView         view = tensor.view();
        EXPECT_EQ(run(*scorer, view), expected);

        // An earlier host copy of the features would still have the old values
        tensor.write(std::vector<f32>(features.size(), -1.0f));
        EXPECT_EQ(::Test::expectValue(view.toHost()).data()[0], -1.0f);

        // The scorer must not keep anything of the previous segment
        EXPECT_EQ(run(*scorer, hostFeatures()), expected);
    }

private:
    static std::string scores(Nn::LabelScorer& scorer, Nn::ScoringContextRef const& context) {
        auto accessor = ::Test::expectValue(scorer.getScoreAccessor(context));
        CPPUNIT_ASSERT(accessor.has_value());
        std::ostringstream result;
        for (Nn::LabelIndex label = 0; label < featureSize; ++label) {
            result << (label > 0 ? " " : "") << (*accessor)->getScore(Nn::TransitionType::INITIAL_LABEL, label);
        }
        return result.str();
    }

    Test::Directory directory_;

protected:
    Nn::ModelCache modelCache_;
};

}  // namespace

/*
 * Models that get a single frame per run
 */

TEST_F(Nn, DeviceFeaturesTest, NoContext) {
    expectScoresWithoutHostCopy("no_context", "2 4 6 | 20 40 60");
}

TEST_F(Nn, DeviceFeaturesTest, FixedContextFeature) {
    expectScoresWithoutHostCopy("fixed_context_feature", "1 2 3 | 12 22 32");
}

TEST_F(Nn, DeviceFeaturesTest, FullContextFeature) {
    expectScoresWithoutHostCopy("full_context_feature", "2 3 4 | 12 22 32");
}

TEST_F(Nn, DeviceFeaturesTest, StatefulTransducer) {
    expectScoresWithoutHostCopy("stateful_transducer", "1 2 3 | 12 22 32");
}

/*
 * Models that get all frames
 */

TEST_F(Nn, DeviceFeaturesTest, FixedContextEncoderStates) {
    expectScoresWithoutHostCopy("fixed_context_encoder_states", "111 222 333 | 113 224 335");
}

TEST_F(Nn, DeviceFeaturesTest, FullContextEncoderStates) {
    expectScoresWithoutHostCopy("full_context_encoder_states", "112 223 334 | 113 224 335");
}

TEST_F(Nn, DeviceFeaturesTest, Stateful) {
    expectScoresWithoutHostCopy("stateful", "111 222 333 | 224 446 668");
}

TEST_F(Nn, DeviceFeaturesTest, StateManaged) {
    expectScoresWithoutHostCopy("state_managed", "111 222 333 | 113 224 335");
}

TEST_F(Nn, DeviceFeaturesTest, PrefixSpeechLm) {
    expectScoresWithoutHostCopy("prefix_speech_lm", "111 222 333 | 113 224 335");
}

/*
 * Encoders
 */

TEST_F(Nn, DeviceFeaturesTest, Encoder) {
    expectScoresWithoutHostCopy("encoder", "112 224 336 | 121 242 363");
}

TEST_F(Nn, DeviceFeaturesTest, ChunkedEncoderWithZeroPadding) {
    expectScoresWithoutHostCopy("chunked_encoder", "12 24 36 | 121 242 363");
}

TEST_F(Nn, DeviceFeaturesTest, ChunkedEncoderWithInterpolation) {
    expectScoresWithoutHostCopy("interpolating_chunked_encoder", "12 24 36 | 70.5 141 211.5");
}

TEST_F(Nn, DeviceFeaturesTest, EncoderOutputsStayOnTheDeviceOfTheSession) {
    for (std::string provider : {"cuda", "cpu"}) {
        if (not useModels("encoder", provider)) {
            return;
        }
        Nn::ModelCache    modelCache;
        Onnx::OnnxEncoder encoder(Core::Configuration(select("label-scorer"), "encoder"), modelCache);
        encoder.addInputs(hostFeatures(), nFrames);
        encoder.signalNoMoreFeatures();
        auto output = ::Test::expectValue(encoder.getNextOutput());
        CPPUNIT_ASSERT(output.has_value());
        EXPECT_EQ(output->encoding.isOnDevice(), provider == "cuda");
    }
}

/*
 * Scorers that need the values in host memory
 */

TEST_F(Nn, DeviceFeaturesTest, ScorersWithoutModel) {
    if (not ::Test::hasCudaDevice()) {
        return;
    }
    setParameter("*.label-scorer.type", "no-op");
    EXPECT_EQ(run(*createLabelScorer(), ::Test::DeviceTensor(features).view()), std::string("1 2 3 | 10 20 30"));
    setParameter("*.label-scorer.type", "prior");
    setParameter("*.label-scorer.negate-input", "true");
    setParameter("*.label-scorer.priori-scale", "0");
    EXPECT_EQ(run(*createLabelScorer(), ::Test::DeviceTensor(features).view()), std::string("-1 -2 -3 | -10 -20 -30"));
}

TEST_F(Nn, DeviceFeaturesTest, SessionsOnTheHost) {
    if (not useModels("fixed_context_feature", "cpu")) {
        return;
    }
    EXPECT_EQ(run(*createLabelScorer(), ::Test::DeviceTensor(features).view()), std::string("1 2 3 | 12 22 32"));
}

TEST_F(Nn, DeviceFeaturesTest, SessionsOnTheHostWithAllFrames) {
    if (not useModels("fixed_context_encoder_states", "cpu")) {
        return;
    }
    EXPECT_EQ(run(*createLabelScorer(), ::Test::DeviceTensor(features).view()), std::string("111 222 333 | 113 224 335"));
}

/*
 * Different ways to pass the frames
 */

// Every frame is a tensor of its own, some in host and some in device memory. The encoder's outputs depend on the order.
TEST_F(Nn, DeviceFeaturesTest, SeparateFramesInDifferentMemory) {
    if (not useModels("encoder")) {
        return;
    }
    std::string const expected = "112 224 336 | 121 242 363";
    auto              scorer   = createLabelScorer();
    for (std::vector<bool> onDevice : {std::vector<bool>{true, true, true}, {false, true, false}, {true, false, true}}) {
        EXPECT_EQ(run(*scorer, [&onDevice](Nn::LabelScorer& labelScorer) {
                      for (size_t t = 0ul; t < nFrames; ++t) {
                          std::vector<f32> values(features.begin() + t * featureSize, features.begin() + (t + 1ul) * featureSize);
                          auto             status = labelScorer.addInput(onDevice[t] ? ::Test::DeviceTensor(values).view() : frame(hostFeatures(), t));
                          if (not status.ok()) {
                              return status;
                          }
                      }
                      return Core::Status();
                  }),
                  expected);
    }
}

TEST_F(Nn, DeviceFeaturesTest, FramesOfDifferentSizeAreAnError) {
    for (std::string provider : {"cuda", "cpu"}) {
        if (not useModels("fixed_context_encoder_states", provider)) {
            return;
        }
        auto scorer = createLabelScorer();
        scorer->reset();
        CPPUNIT_ASSERT(scorer->addInput(frame(hostFeatures(), 0ul)).ok());
        CPPUNIT_ASSERT(scorer->addInput(Nn::DataView(hostFeatures(), featureSize - 1ul)).ok());
        CPPUNIT_ASSERT(scorer->signalNoMoreFeatures().ok());
        auto context = ::Test::expectValue(scorer->getInitialScoringContext());
        EXPECT_FALSE(scorer->getScoreAccessor(context).has_value());
    }
}
