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
#ifndef _PYTHON_FEATURES_HH
#define _PYTHON_FEATURES_HH

#include <vector>

#include <Nn/LabelScorer/DataView.hh>

#pragma push_macro("ensure")  // Macro duplication in numpy.h
#undef ensure
#include <pybind11/pybind11.h>
#pragma pop_macro("ensure")

namespace Python {

/*
 * Array of features that was passed from python
 */
struct Features {
    Nn::DataView        data;
    std::vector<size_t> shape;
};

/*
 * Convert a python object to features without copying its data where possible:
 *  - Tensors in CUDA memory, e.g. of PyTorch, stay there. They are accessed via DLPack
 *    (https://dmlc.github.io/dlpack/latest/python_spec.html) and must be contiguous and of type float32.
 *    Work of the tensor's library that still writes the tensor is waited for. The tensor must not be changed as long as
 *    the features are used, i.e. until the end of the segment.
 *  - Everything else is converted to a numpy array of type float32.
 * Raises a python `TypeError` or `ValueError` if the object can't be used.
 */
Features featuresFromPython(pybind11::object const& object);

}  // namespace Python

#endif  // _PYTHON_FEATURES_HH
