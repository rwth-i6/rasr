/** Copyright 2025 RWTH Aachen University. All rights reserved.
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

#ifndef _LIBRASR_CORPUS_HH
#define _LIBRASR_CORPUS_HH

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace Speech {
class CorpusProcessor;
class CorpusVisitor;
}  // namespace Speech

/*
 * Create bindings for Bliss::Corpus and related classes
 */
void bindCorpus(py::module_& module);

/*
 * Sign the processor on to the visitor through the processor's own signOn, which also signs on what it needs, e.g. the
 * data source of a DataExtractor. Raises ValueError if the processor or that data source is already signed on, where
 * CorpusVisitor::signOn would abort.
 */
void signOnProcessor(Speech::CorpusVisitor& visitor, Speech::CorpusProcessor& processor);

#endif  // _LIBRASR_CORPUS_HH
