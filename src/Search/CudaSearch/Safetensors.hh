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
#ifndef SAFETENSORS_HH
#define SAFETENSORS_HH

#include <string>
#include <unordered_map>
#include <vector>

#include <Core/Expected.hh>
#include <Core/Types.hh>

namespace Search {

/*
 * Weights from a file in the safetensors format, https://huggingface.co/docs/safetensors
 */
class Safetensors {
public:
    static Core::Expected<Safetensors> load(std::string const& path);

    // Values of a float32 tensor. Fails if it doesn't exist or has a different type or shape.
    Core::Expected<std::vector<f32>> tensor(std::string const& name, std::vector<size_t> const& shape) const;

private:
    struct Entry {
        std::string         type;
        std::vector<size_t> shape;
        size_t              begin, end;  // Position in `data_`
    };

    std::string                            path_;
    std::vector<char>                      data_;
    std::unordered_map<std::string, Entry> entries_;
};

}  // namespace Search

#endif  // SAFETENSORS_HH
