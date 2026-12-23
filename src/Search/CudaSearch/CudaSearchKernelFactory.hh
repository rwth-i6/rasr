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
#ifndef CUDA_SEARCH_KERNEL_FACTORY_HH
#define CUDA_SEARCH_KERNEL_FACTORY_HH

#include <memory>

#include <Core/Configuration.hh>

#include "CudaSearchKernel.hh"

namespace Search {

// Create the kernel with the name given by the parameter `kernel`
Core::Expected<std::unique_ptr<CudaSearchKernel>> createCudaSearchKernel(Core::Configuration const& config);

}  // namespace Search

#endif  // CUDA_SEARCH_KERNEL_FACTORY_HH
