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
#ifndef _TEST_SAFETENSORS_FILE_HH
#define _TEST_SAFETENSORS_FILE_HH

#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <Core/Types.hh>

namespace Test {

struct Tensor {
    std::vector<size_t> shape;
    std::vector<f32>    values;
};

// Write a file with a safetensors header, which doesn't have to be valid, and data
inline void writeSafetensors(std::string const& path, std::string const& header, std::vector<f32> const& data) {
    std::ofstream file(path, std::ios::binary);
    u64 const     size = header.size();
    file.write(reinterpret_cast<char const*>(&size), sizeof(size));
    file.write(header.data(), header.size());
    file.write(reinterpret_cast<char const*>(data.data()), data.size() * sizeof(f32));
}

inline void writeSafetensors(std::string const& path, std::map<std::string, Tensor> const& tensors) {
    std::string      header = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::vector<f32> data;
    for (auto const& [name, tensor] : tensors) {
        std::string shape;
        for (size_t size : tensor.shape) {
            shape += (shape.empty() ? "" : ",") + std::to_string(size);
        }
        size_t const begin = data.size() * sizeof(f32);
        data.insert(data.end(), tensor.values.begin(), tensor.values.end());
        header += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size() * sizeof(f32)) + "]}";
    }
    writeSafetensors(path, header + "}", data);
}

}  // namespace Test

#endif  // _TEST_SAFETENSORS_FILE_HH
