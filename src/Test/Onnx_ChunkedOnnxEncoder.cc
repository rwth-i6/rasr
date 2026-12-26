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

#include <memory>
#include <sstream>
#include <string>

#include <Core/Application.hh>
#include <Nn/LabelScorer/ModelCache.hh>
#include <Onnx/OnnxEncoder.hh>
#include <Python/Init.hh>

#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/UnitTest.hh>

namespace py = pybind11;

namespace {

/*
 * Runs a ChunkedOnnxEncoder with a model of data/onnx/subsampling_encoder.py, which picks every 4th feature of a
 * session and also reports the first and last feature of the session. Feature f has the value f, so each output is
 * written as "<picked feature>[<first>-<last>]@<when>": `when` is the feature after whose addition the output became
 * available, or "end" if it only became available at the segment end. "t" marks the trailing output that the model
 * computes past the last feature. A stateful model also reports the number of features in its state, i.e. the features
 * of earlier sessions it has seen: "<picked feature>[<first>-<last>|<state length>]@<when>".
 */
class ChunkedOnnxEncoderTest : public Test::ConfigurableFixture {
public:
    virtual void setUp() {
        setParameter("*.channel", "nil");
        setParameter("*.error.channel", "stderr");
        setParameter("*.encoder.onnx-model.io-map.features", "features");
        setParameter("*.encoder.onnx-model.io-map.outputs", "outputs");
        setParameter("*.encoder.input-step-size", "4");
        setParameter("*.encoder.inputs-per-output", "4");
        setParameter("*.encoder.window-type", "none");
        setParameter("*.encoder.interpolation-mode", "no-interpolation");
    }

protected:
    // Writes the model and points the encoder to it; false if the python package `onnx` is not available
    bool useModel(bool trailingOutput, bool stateful) {
        static Python::Initializer initializer;
        static bool                available = [] {
            // Kept alive until exit since python cannot be re-initialized reliably
            Core::Application::us()->atexit([] { initializer.uninit(); });
            initializer.init();
            py::gil_scoped_acquire gil;
            try {
                py::module_::import("onnx");
                return true;
            }
            catch (py::error_already_set const&) {
                std::cerr << "Skipping test: python package 'onnx' is not available" << std::endl;
                return false;
            }
        }();
        if (not available) {
            return false;
        }

        std::string path = Test::File(directory_, "encoder.onnx").path();
        {
            py::gil_scoped_acquire gil;
            py::dict               script = py::module_::import("runpy").attr("run_path")(Test::dataFile("onnx/subsampling_encoder.py"));
            script["write_model"](path, 4, trailingOutput, stateful);
        }
        setParameter("*.encoder.onnx-model.session.file", path);
        if (stateful) {
            setParameter("*.encoder.state-manager.type", "conformer");
        }
        return true;
    }

    void setEncoderParameter(std::string const& name, std::string const& value) {
        setParameter("*.encoder." + name, value);
    }

    std::unique_ptr<Onnx::ChunkedOnnxEncoder> createEncoder() {
        return std::make_unique<Onnx::ChunkedOnnxEncoder>(select("encoder"), modelCache_);
    }

    static std::string runSegment(Nn::Encoder& encoder, size_t nFeatures) {
        encoder.reset();
        std::ostringstream outputs;
        auto               collectOutputs = [&](std::string const& when) {
            while (auto output = Test::expectValue(encoder.getNextOutput())) {
                f32 const* values = output->encoding.data();
                outputs << (outputs.tellp() > 0 ? " " : "");
                if (values[0] < 0.0f) {
                    outputs << "t";
                }
                else {
                    outputs << values[0];
                }
                outputs << "[" << values[1] << "-" << values[2];
                if (output->encoding.size() > 3ul) {
                    outputs << "|" << values[3];
                }
                outputs << "]@" << when;
            }
        };
        for (size_t f = 0ul; f < nFeatures; ++f) {
            std::shared_ptr<f32[]> feature(new f32[1]{static_cast<f32>(f)});
            encoder.addInput(Nn::DataView(feature, 1ul));
            collectOutputs(std::to_string(f));
        }
        encoder.signalNoMoreFeatures();
        collectOutputs("end");
        return outputs.str();
    }

    std::string run(size_t nFeatures) {
        return runSegment(*createEncoder(), nFeatures);
    }

private:
    Test::Directory directory_;
    Nn::ModelCache  modelCache_;
};

}  // namespace

/*
 * Stateless encoder
 */

TEST_F(Onnx, ChunkedOnnxEncoderTest, ChunksWithoutContext) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    EXPECT_EQ(run(20), std::string("0[0-7]@7 4[0-7]@7 8[8-15]@15 12[8-15]@15 16[16-19]@end"));
}

// Each session also gets the context features, but only the outputs of the chunk center are returned
TEST_F(Onnx, ChunkedOnnxEncoderTest, ChunksWithLeftAndRightContext) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("left-padding", "4");
    setEncoderParameter("right-padding", "4");
    EXPECT_EQ(run(20), std::string("0[0-11]@11 4[0-11]@11 8[4-19]@19 12[4-19]@19 16[12-19]@end"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, FirstChunkSize) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    EXPECT_EQ(run(20), std::string("0[0-3]@3 4[4-11]@11 8[4-11]@11 12[12-19]@19 16[12-19]@19"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, FirstChunkSizeWithRightContext) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    setEncoderParameter("right-padding", "4");
    EXPECT_EQ(run(20), std::string("0[0-7]@7 4[4-15]@15 8[4-15]@15 12[12-19]@end 16[12-19]@end"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, FirstChunkSizeAppliesToEverySegment) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    auto encoder = createEncoder();
    runSegment(*encoder, 10);
    EXPECT_EQ(runSegment(*encoder, 12), std::string("0[0-3]@3 4[4-11]@11 8[4-11]@11"));
}

// Every output position lies in two chunk centers, whose outputs are averaged
TEST_F(Onnx, ChunkedOnnxEncoderTest, OverlappingChunksWithInterpolation) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "4");
    setEncoderParameter("interpolation-mode", "linear");
    EXPECT_EQ(run(16), std::string("0[0-7]@7 4[2-9]@11 8[6-13]@15 12[10-15]@end"));
}

// Outputs are weighted by their position in the unclipped chunk center: in the first chunk [0, 8) of chunk size 12,
// output 0 is at window position 1 (weight 0.5 of the triangular window 0.25, 0.5, 0.25), in the second chunk [0, 12)
// at position 0 (weight 0.25)
TEST_F(Onnx, ChunkedOnnxEncoderTest, FirstChunkSizeWithOverlappingChunksAndWindow) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "12");
    setEncoderParameter("step-size", "4");
    setEncoderParameter("first-chunk-size", "8");
    setEncoderParameter("interpolation-mode", "linear");
    setEncoderParameter("window-type", "triangular");
    EXPECT_EQ(run(16), std::string("0[0-8.33333]@11 4[1-11]@15 8[4-14]@end 12[6.66667-15]@end"));
}

// The outputs of zero-padding prepended to the first chunk are not returned
TEST_F(Onnx, ChunkedOnnxEncoderTest, ZeroPaddingWithLeftContext) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("left-padding", "4");
    setParameter("*.encoder.zero-padding", "true");
    EXPECT_EQ(run(20), std::string("0[0-7]@7 4[0-7]@7 8[4-15]@15 12[4-15]@15 16[12-19]@end"));
}

// The outputs of zero-padding appended to the last chunk are not returned
TEST_F(Onnx, ChunkedOnnxEncoderTest, ZeroPaddingWithRightContext) {
    if (not useModel(false, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("right-padding", "4");
    setParameter("*.encoder.zero-padding", "true");
    EXPECT_EQ(run(20), std::string("0[0-11]@11 4[0-11]@11 8[8-19]@19 12[8-19]@19 16[16-0]@end"));
}

// The trailing output of a session is only returned for the last session of a segment
TEST_F(Onnx, ChunkedOnnxEncoderTest, TrailingOutputAtSegmentEnd) {
    if (not useModel(true, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    EXPECT_EQ(run(18), std::string("0[0-7]@7 4[0-7]@7 8[8-15]@15 12[8-15]@15 16[16-17]@end t[16-17]@end"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, TrailingOutputOfSegmentShorterThanFirstChunk) {
    if (not useModel(true, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    EXPECT_EQ(run(3), std::string("0[0-2]@end t[0-2]@end"));
}

// The trailing output lies past the window of the last chunk and is its frame's only contribution
TEST_F(Onnx, ChunkedOnnxEncoderTest, TrailingOutputWithInterpolation) {
    if (not useModel(true, false)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "4");
    setEncoderParameter("interpolation-mode", "linear");
    EXPECT_EQ(run(18), std::string("0[0-7]@7 4[2-9]@11 8[6-13]@15 12[10-16]@end 16[12-17]@end t[12-17]@end"));
}

/*
 * Stateful encoder: the state length shows that the state covers exactly the features before the session
 */

TEST_F(Onnx, ChunkedOnnxEncoderTest, StatefulChunksWithoutContext) {
    if (not useModel(false, true)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    EXPECT_EQ(run(20), std::string("0[0-7|0]@7 4[0-7|0]@7 8[8-15|8]@15 12[8-15|8]@15 16[16-19|16]@end"));
}

// The state manager drops the right context from the state, so that it is seen again as part of the next session
TEST_F(Onnx, ChunkedOnnxEncoderTest, StatefulChunksWithRightContext) {
    if (not useModel(false, true)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("right-padding", "4");
    setEncoderParameter("state-manager.discard-suffix-length", "4");
    EXPECT_EQ(run(20), std::string("0[0-11|0]@11 4[0-11|0]@11 8[8-19|8]@19 12[8-19|8]@19 16[16-19|16]@end"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, StatefulFirstChunkSize) {
    if (not useModel(false, true)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    EXPECT_EQ(run(20), std::string("0[0-3|0]@3 4[4-11|4]@11 8[4-11|4]@11 12[12-19|12]@19 16[12-19|12]@19"));
}

TEST_F(Onnx, ChunkedOnnxEncoderTest, StatefulFirstChunkSizeWithRightContext) {
    if (not useModel(false, true)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "8");
    setEncoderParameter("first-chunk-size", "4");
    setEncoderParameter("right-padding", "4");
    setEncoderParameter("state-manager.discard-suffix-length", "4");
    EXPECT_EQ(run(20), std::string("0[0-7|0]@7 4[4-15|4]@15 8[4-15|4]@15 12[12-19|12]@end 16[12-19|12]@end"));
}

// The state manager drops the overlap with the next session from the state
TEST_F(Onnx, ChunkedOnnxEncoderTest, StatefulOverlappingChunksWithInterpolation) {
    if (not useModel(false, true)) {
        return;
    }
    setEncoderParameter("chunk-size", "8");
    setEncoderParameter("step-size", "4");
    setEncoderParameter("interpolation-mode", "linear");
    setEncoderParameter("state-manager.discard-suffix-length", "4");
    EXPECT_EQ(run(16), std::string("0[0-7|0]@7 4[2-9|2]@11 8[6-13|6]@15 12[10-15|10]@end"));
}
