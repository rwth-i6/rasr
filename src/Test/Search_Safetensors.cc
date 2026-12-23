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
#include <Search/CudaSearch/Safetensors.hh>
#include <Test/Expected.hh>
#include <Test/File.hh>
#include <Test/SafetensorsFile.hh>
#include <Test/UnitTest.hh>

using Core::StatusCode;

class TestSafetensors : public Test::Fixture {
protected:
    Test::Directory directory_;
    std::string     path_ = Core::joinPaths(directory_.path(), "model.safetensors");

    StatusCode loadWithHeader(std::string const& header) {
        Test::writeSafetensors(path_, header, {1.0f, 2.0f});
        return Test::errorCode(Search::Safetensors::load(path_));
    }
};

TEST_F(Search, TestSafetensors, ReadsTensorsByName) {
    Test::writeSafetensors(path_, {{"a", {{2, 1}, {1.0f, 2.0f}}}, {"b", {{3}, {3.0f, 4.0f, 5.0f}}}});
    auto const file = Test::expectValue(Search::Safetensors::load(path_));
    EXPECT_TRUE(Test::expectValue(file.tensor("b", {3})) == (std::vector<f32>{3.0f, 4.0f, 5.0f}));
    EXPECT_TRUE(Test::expectValue(file.tensor("a", {2, 1})) == (std::vector<f32>{1.0f, 2.0f}));
}

TEST_F(Search, TestSafetensors, RejectsUnexpectedTensors) {
    Test::writeSafetensors(path_, "{\"a\":{\"dtype\":\"F32\",\"shape\":[2,1],\"data_offsets\":[0,8]},"
                                  "\"half\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]},"
                                  "\"short\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}",
                           {1.0f, 2.0f});
    auto const file = Test::expectValue(Search::Safetensors::load(path_));
    EXPECT_TRUE(Test::errorCode(file.tensor("missing", {2})) == StatusCode::NotFound);
    EXPECT_TRUE(Test::errorCode(file.tensor("a", {1, 2})) == StatusCode::InvalidArgument);
    EXPECT_TRUE(Test::errorCode(file.tensor("half", {4})) == StatusCode::InvalidArgument);
    EXPECT_TRUE(Test::errorCode(file.tensor("short", {2})) == StatusCode::InvalidFileFormat);
}

TEST_F(Search, TestSafetensors, RejectsInvalidFiles) {
    EXPECT_TRUE(Test::errorCode(Search::Safetensors::load(path_)) == StatusCode::NotFound);
    EXPECT_TRUE(loadWithHeader("no json") == StatusCode::InvalidFileFormat);
    EXPECT_TRUE(loadWithHeader("[]") == StatusCode::InvalidFileFormat);
    EXPECT_TRUE(loadWithHeader("{\"a\":1}") == StatusCode::InvalidFileFormat);
    EXPECT_TRUE(loadWithHeader("{\"a\":{\"dtype\":\"F32\",\"shape\":[-2],\"data_offsets\":[0,8]}}") == StatusCode::InvalidFileFormat);
    EXPECT_TRUE(loadWithHeader("{\"a\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,12]}}") == StatusCode::InvalidFileFormat);
    EXPECT_TRUE(loadWithHeader("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}") == StatusCode::InvalidFileFormat);
    // Header size beyond the end of the file
    std::ofstream(path_, std::ios::binary) << std::string(8, '\x7f') << "{}";
    EXPECT_TRUE(Test::errorCode(Search::Safetensors::load(path_)) == StatusCode::InvalidFileFormat);
    std::ofstream(path_, std::ios::binary) << "abc";
    EXPECT_TRUE(Test::errorCode(Search::Safetensors::load(path_)) == StatusCode::InvalidFileFormat);
}
