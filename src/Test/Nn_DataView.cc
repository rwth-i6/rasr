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
#include <optional>
#include <vector>

#include <Nn/LabelScorer/DataView.hh>

#include <Test/DeviceTensor.hh>
#include <Test/Expected.hh>
#include <Test/UnitTest.hh>

namespace {

std::vector<f32> values(Nn::DataView const& view) {
    return std::vector<f32>(view.data(), view.data() + view.size());
}

std::vector<f32> hostValues(Nn::DataView const& view) {
    return values(::Test::expectValue(view.toHost()));
}

}  // namespace

TEST(Nn, DataView, HostViewStaysWhereItIs) {
    std::shared_ptr<f32[]> data(new f32[3]{1, 2, 3});
    Nn::DataView           slice(Nn::DataView(data, 3ul), 2ul, 1ul);
    EXPECT_FALSE(slice.isOnDevice());
    EXPECT_EQ(::Test::expectValue(slice.toHost()).data(), static_cast<f32 const*>(data.get() + 1));
}

TEST(Nn, DataView, SlicesOfDeviceTensor) {
    if (not ::Test::hasCudaDevice()) {
        return;
    }
    ::Test::DeviceTensor tensor({0, 1, 2, 3, 4, 5});
    Nn::DataView         slice(tensor.view(), 4ul, 2ul);
    Nn::DataView         sliceOfSlice(slice, 2ul, 1ul);

    EXPECT_TRUE(sliceOfSlice.isOnDevice(Nn::DeviceType::CUDA, 0));
    EXPECT_FALSE(sliceOfSlice.isOnDevice(Nn::DeviceType::CUDA, 1));
    EXPECT_TRUE(hostValues(sliceOfSlice) == std::vector<f32>({3, 4}));
    EXPECT_TRUE(hostValues(slice) == std::vector<f32>({2, 3, 4, 5}));
}

// Later changes of the tensor on the device show whether a slice triggered a copy of its own
TEST(Nn, DataView, SlicesShareOneHostCopy) {
    if (not ::Test::hasCudaDevice()) {
        return;
    }
    ::Test::DeviceTensor tensor({1, 2, 3, 4});
    Nn::DataView         view = tensor.view();
    Nn::DataView         first(view, 2ul, 0ul);
    Nn::DataView         second(view, 2ul, 2ul);

    EXPECT_TRUE(hostValues(first) == std::vector<f32>({1, 2}));
    tensor.write({-1, -1, -1, -1});
    EXPECT_TRUE(hostValues(second) == std::vector<f32>({3, 4}));
}

TEST(Nn, DataView, DeviceTensorLivesAsLongAsItsViews) {
    if (not ::Test::hasCudaDevice()) {
        return;
    }
    std::optional<::Test::DeviceTensor> tensor(std::in_place, std::vector<f32>{1, 2});
    auto                                weak = tensor->weak();
    std::optional<Nn::DataView>         slice(std::in_place, tensor->view(), 1ul, 1ul);
    tensor.reset();
    EXPECT_FALSE(weak.expired());
    EXPECT_TRUE(hostValues(*slice) == std::vector<f32>({2}));
    slice.reset();
    EXPECT_TRUE(weak.expired());
}
