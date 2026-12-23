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
#include <iterator>

// Before the headers of RASR, which define macros such as `verify` and `ensure`
#include <ATen/record_function.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/torch.h>
#include "WhileNode.hh"

#include "GraphedBeamSearch.hh"

namespace Torch {

namespace {

typedef std::vector<at::Tensor>          Tensors;
typedef Search::CudaSearchKernel::Chunk  Chunk;
typedef Search::CudaSearchKernel::Result Result;

constexpr size_t scoreIndex  = 1ul;
constexpr size_t lengthIndex = 4ul;

c10::IValue load(std::string const& path) {
    std::ifstream file(path, std::ios::binary);
    TORCH_CHECK(file.good(), "cannot open ", path);
    std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return torch::pickle_load(data);
}

Core::Status toStatus(std::exception const& error) {
    return Core::Status(Core::StatusCode::Internal, std::string("GraphedBeamSearch: ") + error.what());
}

}  // namespace

class GraphedBeamSearch::Impl {
public:
    int64_t batch, beam, maxFrames, maxSteps, featureDim, blank;

    Impl(std::string const& dir, bool useGraph)
            : init_(dir + "/init.pt2", "model", true),
              step_(dir + "/step.pt2", "model", true),
              stream_(c10::cuda::getStreamFromPool()),
              pool_(0) {
        auto config = load(dir + "/config.pt").toGenericDict();
        batch       = config.at("batch").toInt();
        beam        = config.at("beam").toInt();
        maxFrames   = config.at("max_frames").toInt();
        maxSteps    = maxFrames * (config.at("max_symbols").toInt() + 1);
        featureDim  = config.at("feature_dim").toInt();
        blank       = config.at("blank").toInt();

        torch::NoGradGuard         noGrad;
        c10::cuda::CUDAStreamGuard streamGuard(stream_);
        auto const                 cuda = at::TensorOptions().device(at::kCUDA, 0);

        encoderInput_ = at::zeros({batch, maxFrames, featureDim}, cuda.dtype(at::kFloat));
        Tensors out   = init_.run({encoderInput_}, stream_.stream());
        encoder_      = out[0].clone();
        for (size_t i = 1ul; i < out.size(); ++i) {
            initialState_.push_back(out[i].clone());
            state_.push_back(out[i].clone());
        }
        lengths_      = at::zeros({batch}, cuda.dtype(at::kLong));
        labels_       = at::zeros({maxSteps, batch, beam}, cuda.dtype(at::kInt));
        backPointers_ = at::zeros({maxSteps, batch, beam}, cuda.dtype(at::kInt));
        stepIndex_    = at::zeros({1}, cuda.dtype(at::kLong));
        active_       = at::zeros({}, cuda.dtype(at::kBool));

        if (not useGraph) {
            return;
        }
        for (int i = 0; i < 3; ++i) {  // Lazy initialisations must not happen during the capture
            step(stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_.stream()));
        graph_ = std::make_unique<at::cuda::CUDAGraph>();
        graph_->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        captureWhile(active_, pool_, [this](c10::cuda::CUDAStream s) { step(s); });
        graph_->capture_end();
    }

    // The chunks must stay valid until this returns
    std::vector<Result> decode(std::vector<std::vector<Chunk>> const& segments) {
        torch::NoGradGuard         noGrad;
        c10::cuda::CUDAStreamGuard streamGuard(stream_);
        size_t const               n = segments.size();
        {
            RECORD_FUNCTION("rasr::collect_inputs", {});
            at::Tensor lengths = at::zeros({batch}, at::kLong);
            for (size_t i = 0ul; i < n; ++i) {
                int64_t t = 0;
                for (auto const& chunk : segments[i]) {
                    int64_t const nFrames = chunk.nFrames;
                    encoderInput_[i].narrow(0, t, nFrames).copy_(toTensor(chunk));
                    t += nFrames;
                }
                lengths[i] = t;
            }
            lengths_.copy_(lengths);
        }
        {
            RECORD_FUNCTION("rasr::init", {});
            encoder_.copy_(init_.run({encoderInput_}, stream_.stream())[0]);
            for (size_t i = 0ul; i < state_.size(); ++i) {
                state_[i].copy_(initialState_[i]);
            }
            stepIndex_.zero_();
            active_.copy_((lengths_ > 0).any());
        }
        int64_t steps;
        {
            RECORD_FUNCTION("rasr::search", {});
            if (graph_) {
                graph_->replay();
            }
            else {
                while (active_.item<bool>()) {
                    step(stream_);
                }
            }
            steps = stepIndex_.item<int64_t>();  // Waits for the search
        }
        RECORD_FUNCTION("rasr::traceback", {});
        return traceback(n, steps);
    }

private:
    torch::inductor::AOTIModelPackageLoader init_, step_;
    c10::cuda::CUDAStream                   stream_;
    BodyMemoryPool                          pool_;  // Must outlive the graph
    at::Tensor                              encoderInput_, encoder_, lengths_, labels_, backPointers_, stepIndex_, active_;
    Tensors                                 initialState_, state_;
    std::unique_ptr<at::cuda::CUDAGraph>    graph_;

    // Tensor on the same memory as the chunk
    at::Tensor toTensor(Chunk const& chunk) const {
        bool const onDevice = chunk.data.isOnDevice(Nn::DeviceType::CUDA, 0);
        f32 const* data     = onDevice ? chunk.data.deviceData() : chunk.data.data();
        auto const options  = at::TensorOptions().dtype(at::kFloat).device(onDevice ? at::Device(at::kCUDA, 0) : at::Device(at::kCPU));
        return at::from_blob(const_cast<f32*>(data), {static_cast<int64_t>(chunk.nFrames), featureDim}, options);
    }

    void step(c10::cuda::CUDAStream stream) {
        Tensors inputs = {encoder_, lengths_};
        inputs.insert(inputs.end(), state_.begin(), state_.end());
        Tensors      out = step_.run(inputs, stream.stream());
        size_t const n   = state_.size();
        TORCH_CHECK(out.size() == n + 3, "unexpected number of outputs of the step");
        for (size_t i = 0ul; i < n; ++i) {
            state_[i].copy_(out[i]);
        }
        labels_.index_copy_(0, stepIndex_, out[n].unsqueeze(0));
        backPointers_.index_copy_(0, stepIndex_, out[n + 1].unsqueeze(0));
        stepIndex_.add_(1);
        active_.copy_(out[n + 2]);
    }

    std::vector<Result> traceback(size_t n, int64_t steps) {
        TORCH_CHECK(steps <= maxSteps, "step limit exceeded");
        auto [bestScore, best] = (state_[scoreIndex] / (state_[lengthIndex] + 1)).max(1);
        at::Tensor scores      = state_[scoreIndex].gather(1, best.unsqueeze(1)).squeeze(1);
        at::Tensor history     = at::stack({labels_.narrow(0, 0, steps), backPointers_.narrow(0, 0, steps)}).cpu();
        at::Tensor bestHost    = best.cpu();
        at::Tensor scoresHost  = scores.cpu();
        auto       h           = history.accessor<int, 4>();
        auto       b           = bestHost.accessor<int64_t, 1>();
        auto       s           = scoresHost.accessor<float, 1>();

        std::vector<Result> results(n);
        for (size_t i = 0ul; i < n; ++i) {
            int64_t k        = b[i];
            results[i].score = s[i];
            std::vector<int> labels;  // From the last to the first, including blanks
            for (int64_t t = steps - 1; t >= 0; --t) {
                if (h[0][t][i][k] >= 0) {
                    labels.push_back(h[0][t][i][k]);
                }
                k = h[1][t][i][k];
            }
            u32 frame = 0;
            for (auto label = labels.rbegin(); label != labels.rend(); ++label) {
                if (*label == blank) {
                    ++frame;
                }
                else {
                    results[i].labels.push_back({u32(*label), frame});
                }
            }
        }
        return results;
    }
};

GraphedBeamSearch::GraphedBeamSearch(std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

GraphedBeamSearch::~GraphedBeamSearch() = default;

Core::Expected<std::unique_ptr<GraphedBeamSearch>> GraphedBeamSearch::create(std::string const& packageDir, bool useGraph) {
    try {
        return std::unique_ptr<GraphedBeamSearch>(new GraphedBeamSearch(std::make_unique<Impl>(packageDir, useGraph)));
    }
    catch (std::exception const& error) {
        return std::unexpected(toStatus(error));
    }
}

size_t GraphedBeamSearch::maxSegments() const {
    return impl_->batch;
}

size_t GraphedBeamSearch::maxSegmentFrames() const {
    return impl_->maxFrames;
}

size_t GraphedBeamSearch::featureDim() const {
    return impl_->featureDim;
}

size_t GraphedBeamSearch::nLabels() const {
    return impl_->blank;
}

Core::Expected<std::vector<Result>> GraphedBeamSearch::decode(std::vector<std::vector<Chunk>> const& segments) {
    // Data on another device goes through the host
    std::vector<std::vector<Chunk>> inputs = segments;
    for (auto& segment : inputs) {
        for (auto& chunk : segment) {
            if (not chunk.data.isOnDevice(Nn::DeviceType::CUDA, 0)) {
                chunk.data = TRY(chunk.data.toHost());
            }
        }
    }
    try {
        return impl_->decode(inputs);
    }
    catch (std::exception const& error) {
        return std::unexpected(toStatus(error));
    }
}

}  // namespace Torch
