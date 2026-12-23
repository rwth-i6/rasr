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
#include <Search/CudaSearch/CudaSearch.hh>
#include <Search/Module.hh>
#include <Test/Expected.hh>
#include <Test/Lexicon.hh>
#include <Test/UnitTest.hh>

namespace {

using Core::StatusCode;

// Finds one label per frame, which is the first value of the frame. Negative values are blank, 99 makes the search fail.
class FakeKernel : public Search::CudaSearchKernel {
public:
    size_t maxSegments() const override {
        return 2;
    }
    size_t maxSegmentFrames() const override {
        return 4;
    }
    size_t featureDim() const override {
        return 2;
    }
    size_t nLabels() const override {
        return 3;
    }
    Core::Expected<std::vector<Result>> decode(std::vector<std::vector<Chunk>> const& segments) override {
        std::vector<Result> results;
        for (auto const& segment : segments) {
            Result result{{}, -1.5f};
            u32    frame = 0;
            for (auto const& chunk : segment) {
                for (size_t t = 0ul; t < chunk.nFrames; ++t, ++frame) {
                    f32 const label = chunk.data[2 * t];
                    if (label == 99.0f) {
                        return std::unexpected(Core::Status(StatusCode::Internal, "failure"));
                    }
                    if (label >= 0.0f) {
                        result.labels.push_back({u32(label), frame});
                    }
                }
            }
            results.push_back(result);
        }
        return results;
    }
};

// Encoder states with these labels for `FakeKernel`
Nn::DataView features(std::vector<f32> const& labels) {
    std::shared_ptr<f32[]> data(new f32[2 * labels.size()]());
    for (size_t t = 0ul; t < labels.size(); ++t) {
        data[2 * t] = labels[t];
    }
    return Nn::DataView(std::shared_ptr<f32 const[]>(data), 2 * labels.size());
}

}  // namespace

class TestCudaSearch : public Test::Fixture {
public:
    void setUp() {
        EXPECT_TRUE(search_.setModelCombination(modelCombination({"a", "b", "c", "blank"})));
    }

protected:
    typedef Search::CudaSearch::SegmentHandle Handle;

    Search::CudaSearch search_{Core::Configuration(), std::make_unique<FakeKernel>()};

    static Speech::ModelCombination modelCombination(std::vector<std::string> const& lemmas) {
        auto lexicon = Core::ref(new Test::Lexicon());
        lexicon->addPhoneme("p");
        for (auto const& lemma : lemmas) {
            lexicon->addLemma(lemma, "p");
        }
        return Speech::ModelCombination(Core::Configuration(), Speech::ModelCombination::useLexicon, 0, lexicon);
    }

    Handle addSegment(std::vector<std::vector<f32>> const& chunks) {
        Handle const segment = Test::expectValue(search_.addSegment());
        for (auto const& chunk : chunks) {
            EXPECT_TRUE(search_.putFeatures(segment, features(chunk), chunk.size()).ok());
        }
        return segment;
    }

    Handle addCompleteSegment(std::vector<std::vector<f32>> const& chunks) {
        Handle const segment = addSegment(chunks);
        EXPECT_TRUE(search_.signalNoMoreFeatures(segment).ok());
        return segment;
    }

    // Words with their end times, e.g. "a:1 b:3"
    std::string result(Handle segment) const {
        std::string text;
        auto const  traceback = search_.getCurrentBestTraceback(segment);
        for (auto const& item : *traceback) {
            text += (text.empty() ? "" : " ") + std::string(item.pronunciation->lemma()->name()) + ":" + std::to_string(item.time);
        }
        return text;
    }
};

TEST_F(Search, TestCudaSearch, DecodesSegmentsInOneStep) {
    Handle const first = addCompleteSegment({{0, -1}, {2}}), second = addCompleteSegment({{1}});
    EXPECT_FALSE(search_.isFinished(first));
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    EXPECT_TRUE(search_.isFinished(first) and search_.isFinished(second));
    EXPECT_EQ(std::string("a:1 c:3"), result(first));
    EXPECT_EQ(std::string("b:1"), result(second));
    EXPECT_FALSE(Test::expectValue(search_.decodeStep()));
}

TEST_F(Search, TestCudaSearch, ReturnsScoreAsCost) {
    Handle const segment = addCompleteSegment({{0}});
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    EXPECT_EQ(1.5f, search_.getCurrentBestTraceback(segment)->front().score.acoustic);
}

TEST_F(Search, TestCudaSearch, WaitsForCompleteSegments) {
    Handle const incomplete = addSegment({{0}}), complete = addCompleteSegment({{1}});
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    EXPECT_TRUE(search_.isFinished(complete));
    EXPECT_FALSE(search_.isFinished(incomplete));
    EXPECT_FALSE(Test::expectValue(search_.decodeStep()));

    EXPECT_TRUE(search_.putFeatures(incomplete, features({2}), 1).ok());
    EXPECT_TRUE(search_.signalNoMoreFeatures(incomplete).ok());
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    EXPECT_EQ(std::string("a:1 c:2"), result(incomplete));
}

TEST_F(Search, TestCudaSearch, DecodesEmptySegment) {
    Handle const segment = addCompleteSegment({});
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    EXPECT_TRUE(search_.isFinished(segment));
    EXPECT_EQ(std::string(), result(segment));
}

TEST_F(Search, TestCudaSearch, FinishedSegmentsMakeSpaceForNewOnes) {
    addCompleteSegment({{0}});
    addSegment({});
    EXPECT_TRUE(Test::errorCode(search_.addSegment()) == StatusCode::FailedPrecondition);
    EXPECT_TRUE(Test::expectValue(search_.decodeStep()));
    addSegment({});
    EXPECT_EQ(size_t(3), search_.segments().size());
}

TEST_F(Search, TestCudaSearch, RejectsInvalidFeatures) {
    Handle const segment = addSegment({{0, 0, 0}});
    EXPECT_TRUE(search_.putFeatures(segment, features({0}), 2).code() == StatusCode::InvalidArgument);     // Wrong size
    EXPECT_TRUE(search_.putFeatures(segment, features({0, 0}), 2).code() == StatusCode::InvalidArgument);  // Too long
    EXPECT_TRUE(search_.putFeatures(segment + 1, features({0}), 1).code() == StatusCode::FailedPrecondition);
    EXPECT_TRUE(search_.putFeatures(segment, features({0}), 1).ok());  // As long as allowed
    EXPECT_TRUE(search_.signalNoMoreFeatures(segment).ok());
    EXPECT_TRUE(search_.putFeatures(segment, features({}), 0).code() == StatusCode::FailedPrecondition);
}

TEST_F(Search, TestCudaSearch, ReturnsErrorOfTheKernel) {
    Handle const segment = addCompleteSegment({{99}});
    EXPECT_TRUE(Test::errorCode(search_.decodeStep()) == StatusCode::Internal);
    EXPECT_FALSE(search_.isFinished(segment));
    search_.removeSegment(segment);
    EXPECT_FALSE(Test::expectValue(search_.decodeStep()));
}

TEST_F(Search, TestCudaSearch, NeedsALemmaForEachLabel) {
    EXPECT_FALSE(search_.setModelCombination(modelCombination({"a", "b"})));
}

TEST_F(Search, TestCudaSearch, UnknownKernelIsAnError) {
    Core::Configuration config;
    config.set("*.kernel", "unknown");
    EXPECT_TRUE(Test::errorCode(Search::Module::instance().createSearchAlgorithmV3(Core::Configuration(config, "search"))) == StatusCode::NotFound);
}
