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
#ifndef _TEST_ONNX_MODELS_HH
#define _TEST_ONNX_MODELS_HH

#include <pybind11/pybind11.h>

#include <iostream>

#include <Core/Application.hh>
#include <Python/Init.hh>

namespace Test {

// Starts python for the scripts in data/onnx that write the models of the tests
// Returns false if the python package `onnx`, which they need, is not available
inline bool canWriteOnnxModels() {
    static Python::Initializer initializer;
    static bool                available = [] {
        // Kept alive until exit since python cannot be re-initialized reliably
        Core::Application::us()->atexit([] { initializer.uninit(); });
        initializer.init();
        pybind11::gil_scoped_acquire gil;
        try {
            pybind11::module_::import("onnx");
            return true;
        }
        catch (pybind11::error_already_set const&) {
            std::cerr << "Skipping test: python package 'onnx' is not available" << std::endl;
            return false;
        }
    }();
    return available;
}

}  // namespace Test

#endif  // _TEST_ONNX_MODELS_HH
