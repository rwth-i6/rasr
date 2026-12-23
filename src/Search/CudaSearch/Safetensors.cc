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
#include "Safetensors.hh"

#include <bit>
#include <cstring>
#include <fstream>

#include <third_party/rapidjson/document.h>

namespace Search {

static_assert(std::endian::native == std::endian::little, "The format is little endian");

namespace {

// Whether `value` has a member that is an array of sizes
bool hasSizes(rapidjson::Value const& value, char const* member) {
    if (not value.HasMember(member) or not value[member].IsArray()) {
        return false;
    }
    for (auto const& size : value[member].GetArray()) {
        if (not size.IsUint64()) {
            return false;
        }
    }
    return true;
}

std::string toString(std::vector<size_t> const& shape) {
    std::string text;
    for (size_t size : shape) {
        text += (text.empty() ? "" : ", ") + std::to_string(size);
    }
    return "[" + text + "]";
}

}  // namespace

Core::Expected<Safetensors> Safetensors::load(std::string const& path) {
    auto const invalid = [&](std::string const& reason) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidFileFormat, path + " is not a valid safetensors file: " + reason));
    };
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (not file) {
        return std::unexpected(Core::Status(Core::StatusCode::NotFound, "Cannot open " + path));
    }
    u64 const fileSize   = file.tellg();
    u64       headerSize = 0ul;
    file.seekg(0);
    if (fileSize < sizeof(headerSize) or not file.read(reinterpret_cast<char*>(&headerSize), sizeof(headerSize)) or headerSize > fileSize - sizeof(headerSize)) {
        return invalid("incomplete header");
    }
    std::string header(headerSize, '\0');
    Safetensors result;
    result.path_ = path;
    result.data_.resize(fileSize - sizeof(headerSize) - headerSize);
    if (not file.read(header.data(), header.size()) or not file.read(result.data_.data(), result.data_.size())) {
        return std::unexpected(Core::Status(Core::StatusCode::DataLoss, "Cannot read " + path));
    }

    rapidjson::Document json;
    json.Parse(header.data(), header.size());
    if (json.HasParseError() or not json.IsObject()) {
        return invalid("the header is not a JSON object");
    }
    for (auto const& member : json.GetObject()) {
        std::string const name  = member.name.GetString();
        auto const&       value = member.value;
        if (name == "__metadata__") {
            continue;
        }
        if (not value.IsObject() or not value.HasMember("dtype") or not value["dtype"].IsString() or not hasSizes(value, "shape") or not hasSizes(value, "data_offsets") or value["data_offsets"].Size() != 2u) {
            return invalid("invalid entry for tensor " + name);
        }
        Entry entry{value["dtype"].GetString(), {}, value["data_offsets"][0].GetUint64(), value["data_offsets"][1].GetUint64()};
        for (auto const& size : value["shape"].GetArray()) {
            entry.shape.push_back(size.GetUint64());
        }
        if (entry.begin > entry.end or entry.end > result.data_.size()) {
            return invalid("tensor " + name + " is outside of the file");
        }
        result.entries_.emplace(name, std::move(entry));
    }
    return result;
}

Core::Expected<std::vector<f32>> Safetensors::tensor(std::string const& name, std::vector<size_t> const& shape) const {
    auto const it = entries_.find(name);
    if (it == entries_.end()) {
        return std::unexpected(Core::Status(Core::StatusCode::NotFound, path_ + " has no tensor " + name));
    }
    Entry const& entry = it->second;
    if (entry.type != "F32" or entry.shape != shape) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidArgument, "Tensor " + name + " in " + path_ + " is " + entry.type + " " + toString(entry.shape) + " instead of F32 " + toString(shape)));
    }
    size_t size = 1ul;
    for (size_t s : shape) {
        size *= s;
    }
    if (entry.end - entry.begin != size * sizeof(f32)) {
        return std::unexpected(Core::Status(Core::StatusCode::InvalidFileFormat, "Tensor " + name + " in " + path_ + " has the wrong number of bytes"));
    }
    std::vector<f32> values(size);
    std::memcpy(values.data(), data_.data() + entry.begin, size * sizeof(f32));
    return values;
}

}  // namespace Search
