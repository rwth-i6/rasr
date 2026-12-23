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
#ifndef _TEST_DEVICE_TENSOR_HH
#define _TEST_DEVICE_TENSOR_HH

#include <iostream>
#include <memory>
#include <vector>

#include <cppunit/extensions/HelperMacros.h>

#include <Nn/LabelScorer/DataView.hh>
#include <Nn/LabelScorer/Device.hh>

namespace Test {

// Whether tests can use a CUDA device, prints a message if not
inline bool hasCudaDevice() {
    static bool const available = [] {
        auto memory = Nn::allocateDeviceMemory(Nn::DeviceType::CUDA, 0, sizeof(f32));
        if (not memory) {
            std::cerr << "Skipping test: no CUDA device (" << memory.error().message() << ")" << std::endl;
            return false;
        }
        Nn::freeDeviceMemory(Nn::DeviceType::CUDA, *memory);
        return true;
    }();
    return available;
}

// Tensor in the memory of CUDA device 0 that is shared with the views on it
class DeviceTensor {
public:
    DeviceTensor(std::vector<f32> const& values)
            : size_(values.size()) {
        auto memory = Nn::allocateDeviceMemory(Nn::DeviceType::CUDA, 0, size_ * sizeof(f32));
        CPPUNIT_ASSERT(memory.has_value());
        data_ = std::shared_ptr<f32[]>(static_cast<f32*>(*memory), [](f32* data) { Nn::freeDeviceMemory(Nn::DeviceType::CUDA, data); });
        write(values);
    }

    void write(std::vector<f32> const& values) {
        CPPUNIT_ASSERT_EQUAL(size_, values.size());
        CPPUNIT_ASSERT(Nn::copyToDevice(Nn::DeviceType::CUDA, data_.get(), {{values.data(), size_ * sizeof(f32)}}).ok());
    }

    Nn::DataView view() const {
        return Nn::DataView(data_, size_, Nn::DeviceType::CUDA, 0);
    }

    std::weak_ptr<f32[]> weak() const {
        return data_;
    }

private:
    size_t                 size_;
    std::shared_ptr<f32[]> data_;
};

}  // namespace Test

#endif  // _TEST_DEVICE_TENSOR_HH
