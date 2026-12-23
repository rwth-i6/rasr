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
#ifndef TORCH_LOOP_CONDITION_HH
#define TORCH_LOOP_CONDITION_HH

#include <cuda_runtime.h>

// Launch a kernel that sets the condition of a conditional graph node to the bool at the device address `condition`.
cudaError_t launchSetCondition(cudaStream_t stream, cudaGraphConditionalHandle handle, bool const* condition);

#endif  // TORCH_LOOP_CONDITION_HH
