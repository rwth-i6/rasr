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

#ifndef ONNX_SHARED_INITIALIZERS_HH
#define ONNX_SHARED_INITIALIZERS_HH

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "Session.hh"

namespace Onnx {

/*
 * The initializers of one ONNX model which are stored in external data files, shared process-wide with the other
 * models that reference the same data. This allows exporting several graphs that point into one weights file:
 * the weights are stored on disk once and loaded into memory once.
 *
 * Initializers are identified by the external data file (its device and inode, so different paths to the same file
 * match), offset, data type and shape; their names may differ between the models. Initializers stored inside the
 * .onnx file itself are left to ONNX Runtime and not shared.
 *
 * The tensors are handed to ONNX Runtime via `AddInitializer`. ONNX Runtime only uses them if they already reside on
 * the device where it plans to place the initializer, therefore they are created on the device of the execution
 * provider (CPU: memory-mapped from the external data file, CUDA: memory of the session's device). A tensor is
 * released once the last SharedInitializers object referring to it is destroyed.
 *
 * Errors are reported by exceptions, like the ONNX Runtime C++ API used here does.
 */
class SharedInitializers {
public:
    struct Statistics {
        size_t newInitializers    = 0ul;
        size_t newBytes           = 0ul;
        size_t sharedInitializers = 0ul;
        size_t sharedBytes        = 0ul;
    };

    /*
     * Registers the external initializers of the model in the session options, reusing those already loaded for
     * other models. Returns nullptr if the model has no external initializers to share.
     * `cudaDevice` is the device of the CUDA execution provider, which must be the current CUDA device; it is ignored
     * on CPU. The returned object must outlive the session created with these options.
     */
    static std::unique_ptr<SharedInitializers> create(std::string const& modelFile, ExecutionProviderType provider, int cudaDevice, Ort::SessionOptions& sessionOptions);

    ~SharedInitializers();

    // Counts the registered initializers. ONNX Runtime may still not use some of them, e.g. if a graph optimization
    // replaces an initializer by a transformed one.
    Statistics const& statistics() const;

    // Shared by the sessions using the same set of external data files, pass it when creating the session
    OrtPrepackedWeightsContainer* prepackedWeightsContainer() const;

    /*
     * Drop the resident pages of memory-mapped initializers. Call this after creating the session:
     * ONNX Runtime copies most weights into pre-packed buffers, so the original pages are mostly not
     * needed anymore. Pages which are still used are read again from the page cache on access.
     */
    void releaseHostPages();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    SharedInitializers();
};

}  // namespace Onnx

#endif  // ONNX_SHARED_INITIALIZERS_HH
