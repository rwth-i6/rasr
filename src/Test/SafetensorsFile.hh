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

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <Core/Types.hh>

namespace Test {

struct Tensor {
    std::vector<size_t> shape;
    std::vector<f32>    values;  // Can be empty if all of them are 0
};

inline void writeSafetensorsHeader(std::ofstream& file, std::string const& header) {
    u64 const size = header.size();
    file.write(reinterpret_cast<char const*>(&size), sizeof(size));
    file.write(header.data(), header.size());
}

// Write a file with a safetensors header, which doesn't have to be valid, and data
inline void writeSafetensors(std::string const& path, std::string const& header, std::vector<f32> const& data) {
    std::ofstream file(path, std::ios::binary);
    writeSafetensorsHeader(file, header);
    file.write(reinterpret_cast<char const*>(data.data()), data.size() * sizeof(f32));
}

inline void writeSafetensors(std::string const& path, std::map<std::string, Tensor> const& tensors) {
    auto const size = [](Tensor const& tensor) {
        return std::accumulate(tensor.shape.begin(), tensor.shape.end(), sizeof(f32), std::multiplies<size_t>());
    };
    std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
    size_t      end    = 0ul;
    for (auto const& [name, tensor] : tensors) {
        std::string shape;
        for (size_t dim : tensor.shape) {
            shape += (shape.empty() ? "" : ",") + std::to_string(dim);
        }
        size_t const begin = end;
        end += size(tensor);
        header += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    }
    size_t dataBegin;
    {
        std::ofstream file(path, std::ios::binary);
        writeSafetensorsHeader(file, header + "}");
        dataBegin = file.tellp();
        for (auto const& [name, tensor] : tensors) {
            if (tensor.values.empty()) {
                file.seekp(size(tensor), std::ios::cur);  // Reads as 0 and takes no space
            }
            else {
                file.write(reinterpret_cast<char const*>(tensor.values.data()), size(tensor));
            }
        }
    }
    std::filesystem::resize_file(path, dataBegin + end);
}

}  // namespace Test

#endif  // _TEST_SAFETENSORS_FILE_HH
