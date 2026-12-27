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

#include <string>
#include <string_view>
#include <vector>

#include <Core/Protobuf.hh>
#include <Test/UnitTest.hh>

namespace Core {

namespace {

using namespace std::string_view_literals;

StatusCode parse(std::string_view message, std::vector<ProtobufField>& fields) {
    return forEachProtobufField(message, [&](ProtobufField const& field) {
               fields.push_back(field);
               return Status();
           })
            .code();
}

StatusCode parse(std::string_view message) {
    std::vector<ProtobufField> fields;
    return parse(message, fields);
}

}  // namespace

TEST(Core, Protobuf, ReadsFieldsAndSkipsFixedSizeValues) {
    // 1: varint 300, 2: 64 bit value, 3: "abc", 4: 32 bit value, 16: varint 1
    std::vector<ProtobufField> fields;
    EXPECT_TRUE(parse("\x08\xac\x02\x11\x01\x02\x03\x04\x05\x06\x07\x08\x1a\x03\x61\x62\x63\x25\x01\x02\x03\x04\x80\x01\x01"sv, fields) == StatusCode::Ok);
    EXPECT_EQ(5ul, fields.size());
    EXPECT_EQ(1u, fields[0].number);
    EXPECT_EQ(u64(300), fields[0].varint);
    EXPECT_EQ(1u, fields[1].wireType);
    EXPECT_EQ(std::string("abc"), std::string(fields[2].bytes));
    EXPECT_EQ(5u, fields[3].wireType);
    EXPECT_EQ(16u, fields[4].number);
    EXPECT_EQ(u64(1), fields[4].varint);
}

TEST(Core, Protobuf, EmptyMessageHasNoFields) {
    std::vector<ProtobufField> fields;
    EXPECT_TRUE(parse(""sv, fields) == StatusCode::Ok);
    EXPECT_TRUE(fields.empty());
}

TEST(Core, Protobuf, MalformedMessagesAreErrors) {
    EXPECT_TRUE(parse("\x08"sv) == StatusCode::InvalidFileFormat);                                              // missing value
    EXPECT_TRUE(parse("\x08\xff"sv) == StatusCode::InvalidFileFormat);                                          // truncated varint
    EXPECT_TRUE(parse("\x08\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"sv) == StatusCode::InvalidFileFormat);  // varint longer than 64 bits
    EXPECT_TRUE(parse("\x0a\x05\x61"sv) == StatusCode::InvalidFileFormat);                                      // bytes beyond the end
    EXPECT_TRUE(parse("\x0d\x01\x02"sv) == StatusCode::InvalidFileFormat);                                      // truncated 32 bit value
    EXPECT_TRUE(parse("\x0c"sv) == StatusCode::InvalidFileFormat);                                              // unsupported wire type
}

TEST(Core, Protobuf, StopsAtFirstErrorOfVisitor) {
    int    visited = 0;
    Status status  = forEachProtobufField("\x08\x01\x08\x02"sv, [&](ProtobufField const&) {
        ++visited;
        return Status(StatusCode::NotFound, "visitor failed");
    });
    EXPECT_TRUE(status.code() == StatusCode::NotFound);
    EXPECT_EQ(1, visited);
}

}  // namespace Core
