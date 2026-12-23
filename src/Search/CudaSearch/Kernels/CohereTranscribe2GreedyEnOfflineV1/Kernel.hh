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
#ifndef COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_KERNEL_HH
#define COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_KERNEL_HH

#include <memory>
#include <string>

#include "../../CudaSearchKernel.hh"

namespace Search {
namespace CohereTranscribe2GreedyEnOfflineV1 {

// Kernel cohere-transcribe-2.0_greedy-en_offline_v1, see doc/cuda_search/cohere-transcribe-2.0_greedy-en_offline_v1.rst
Core::Expected<std::unique_ptr<CudaSearchKernel>> create(std::string const& modelFile, size_t maxSegments, size_t maxSegmentFrames);

}  // namespace CohereTranscribe2GreedyEnOfflineV1
}  // namespace Search

#endif  // COHERE_TRANSCRIBE_2_GREEDY_EN_OFFLINE_V1_KERNEL_HH
