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

#include <fstream>
#include <string>
#include <vector>

#include <Core/Configuration.hh>
#include <Core/Parameter.hh>
#include <Test/File.hh>
#include <Test/UnitTest.hh>

namespace {

std::string read(Core::Configuration const& config, std::string const& name) {
    return Core::ParameterString(name.c_str(), "", "<unset>")(config);
}

}  // namespace

// Values set in code may contain quotes, e.g. text from a client
TEST(Core, Configuration, SetKeepsQuotes) {
    std::vector<std::string> values = {"plain", "", "don't", "rock 'n' roll", "'quoted'", "say \"hi\"", "\"double\"", "it's \"mixed\""};
    for (auto const& value : values) {
        Core::Configuration config;
        config.set("*.value", value);
        EXPECT_EQ(read(config, "value"), value);
    }
}

// In config files and on the command line, quotes around a value are syntax and are removed
TEST(Core, Configuration, ParsersRemoveQuotes) {
    Core::Configuration config;

    // ::Test: inside a test case, Test is CppUnit::Test
    ::Test::Directory dir;
    std::string       path = ::Test::File(dir, "test.config").path();
    // In files, '"' ends a value, so only single quotes reach the removal of quotes
    std::ofstream(path.c_str()) << "[*]\nfile-single = 'a b'\nfile-plain = a b\n";
    EXPECT_TRUE(config.setFromFile(path));

    // A leading '.' makes the option name absolute instead of relative to the application
    config.setFromCommandline({"unit-test", "--.*.command-line-equals='a b'", "--.*.command-line-separate", "\"a b\""});

    for (std::string name : {"file-single", "file-plain", "command-line-equals", "command-line-separate"}) {
        EXPECT_EQ(read(config, name), std::string("a b"));
    }

    // Only matching quotes around the whole value are removed
    std::vector<std::string> kept      = {"'a b\"", "\"a b'", "a 'b' c", "'a b", "'"};
    std::vector<std::string> arguments = {"unit-test"};
    for (size_t i = 0; i < kept.size(); ++i) {
        arguments.push_back("--.*.kept-" + std::to_string(i) + "=" + kept[i]);
    }
    config.setFromCommandline(arguments);
    for (size_t i = 0; i < kept.size(); ++i) {
        EXPECT_EQ(read(config, "kept-" + std::to_string(i)), kept[i]);
    }
    config.setFromCommandline({"unit-test", "--.*.empty=''"});
    EXPECT_EQ(read(config, "empty"), std::string(""));
}
