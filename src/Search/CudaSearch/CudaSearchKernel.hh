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
#ifndef CUDA_SEARCH_KERNEL_HH
#define CUDA_SEARCH_KERNEL_HH

#include <vector>

#include <Core/Expected.hh>
#include <Nn/LabelScorer/DataView.hh>

namespace Search {

/*
 * GPU part of `CudaSearch`: model and search logic for a batch of complete segments, from the encoder states to the labels.
 */
class CudaSearchKernel {
public:
    // Consecutive encoder states of a segment, `data` has `nFrames` * `featureDim()` values
    struct Chunk {
        Nn::DataView data;
        size_t       nFrames;
    };

    struct Label {
        u32 id;
        u32 frame;  // Frame in which the label was found, or its position in the result if the search isn't time-synchronous
    };

    struct Result {
        std::vector<Label> labels;       // Without blanks
        f32                score = 0.0;  // Log probability of the segment, or 0 if the kernel doesn't compute it
    };

    virtual ~CudaSearchKernel() = default;

    virtual size_t maxSegments() const      = 0;
    virtual size_t maxSegmentFrames() const = 0;
    virtual size_t featureDim() const       = 0;
    virtual size_t nLabels() const          = 0;  // All label ids are smaller. Includes blank unless it is the last label.

    // Decode up to `maxSegments()` segments with up to `maxSegmentFrames()` frames each, which can also be empty.
    // Returns one result per segment.
    virtual Core::Expected<std::vector<Result>> decode(std::vector<std::vector<Chunk>> const& segments) = 0;
};

}  // namespace Search

#endif  // CUDA_SEARCH_KERNEL_HH
