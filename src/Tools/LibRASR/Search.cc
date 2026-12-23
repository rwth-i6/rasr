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

#include "Search.hh"

#include <sstream>

#include <Lm/ScaledLanguageModel.hh>
#include <Nn/LabelScorer/ScaledLabelScorer.hh>
#include <Python/Search.hh>
#include <Speech/ModelCombination.hh>

#include "Errors.hh"

// Return the lanuage model
Lm::ScaledLanguageModel* getLanguageModel(Speech::ModelCombination& modelCombination) {
    return modelCombination.languageModel().get();
}

// Return the label scorer
Nn::ScaledLabelScorer* getLabelScorer(Speech::ModelCombination& modelCombination, size_t index = 0) {
    return dynamic_cast<Nn::ScaledLabelScorer*>(modelCombination.labelScorer(index).get());
}

void bindSearchAlgorithm(py::module_& module) {
    /*
     * ========================
     * === Traceback ==========
     * ========================
     */
    py::class_<TracebackItem> pyTracebackItem(
            module,
            "TracebackItem",
            "Represents attributes of a single traceback item.");
    pyTracebackItem.def_readwrite("lemma", &TracebackItem::lemma);
    pyTracebackItem.def_readwrite("am_score", &TracebackItem::amScore);
    pyTracebackItem.def_readwrite("lm_score", &TracebackItem::lmScore);
    pyTracebackItem.def_readwrite("start_time", &TracebackItem::startTime);
    pyTracebackItem.def_readwrite("end_time", &TracebackItem::endTime);

    pyTracebackItem.def(
            "__repr__",
            [](TracebackItem const& t) {
                std::stringstream ss;
                ss << "<TracebackItem(";
                ss << "lemma='" << t.lemma << "'";
                ss << ", am_score=" << t.amScore;
                ss << ", lm_score=" << t.lmScore;
                ss << ", start_time=" << t.startTime;
                ss << ", end_time=" << t.endTime;
                ss << ")>";
                return ss.str();
            });

    pyTracebackItem.def(
            "__str__",
            [](TracebackItem const& t) {
                return t.lemma;
            });

    /*
     * =========================
     * === Model Combination ===
     * =========================
     */

    py::class_<Speech::ModelCombination> pyModelCombination(
            module,
            "ModelCombination",
            "Combination of lexicon, acoustic model, label scorer and language model.");

    pyModelCombination.def(
            "label_scorer",
            &getLabelScorer,
            py::arg("index") = 0ul,
            py::return_value_policy::reference_internal,
            "Return the label scorer.");

    pyModelCombination.def(
            "language_model",
            &getLanguageModel,
            py::return_value_policy::reference_internal,
            "Return the language model.");

    py::class_<Lm::ScaledLanguageModel> pyScaledLanguageModel(
            module,
            "ScaledLanguageModel",
            "Language model with configurable scale.");

    pyScaledLanguageModel.def(
            "set_scale",
            [](Lm::ScaledLanguageModel& lm, Mc::Scale scale) {
                lm.setOwnScale(scale / lm.parentScale());
            },
            py::arg("scale"),
            "Set the effective LM scale, overriding the value from the config.");

    pyScaledLanguageModel.def(
            "scale",
            &Lm::ScaledLanguageModel::scale,
            "Return the current effective LM scale.");

    /*
     * ========================
     * === Search Algorithm ===
     * ========================
     */
    py::class_<SearchAlgorithm> pySearchAlgorithm(
            module,
            "SearchAlgorithm",
            "Class that can perform recognition using RASR.\n\n"
            "The search algorithm is configured with a RASR config object.\n"
            "It works by calling `enter_segment()`, passing segment features\n"
            "via `put_feature` or `put_features` and finally calling `finish_segment()`.\n"
            "Intermediate and final results can be retrieved via `get_current_best_traceback()`.\n"
            "There is also a convenience function `recognize_segment` that performs all\n"
            "these steps in one go given an array of segment features.\n\n"
            "Errors, e.g. a failing model run, raise a `RuntimeError`. After an error, the current segment can't be continued:\n"
            "until the next `enter_segment`, all other calls raise the same error without running the search again.");

    pySearchAlgorithm.def(
            py::init<const Core::Configuration&>(),
            py::arg("config"),
            "Initialize search algorithm using a RASR config.");

    pySearchAlgorithm.def(
            "enter_segment",
            [](SearchAlgorithm& self, std::string const& name) { throwOnError(self.enterSegment(name)); },
            py::arg("name") = "",
            "Call at the beginning of a new segment.\n\n"
            "Opens a `segment` element in the log so that all messages until\n"
            "`finish_segment()` are grouped under it. The optional `name` is only\n"
            "used to identify the segment in the log.");

    pySearchAlgorithm.def(
            "finish_segment",
            [](SearchAlgorithm& self) { throwOnError(self.finishSegment()); },
            "Call after all features of the current segment have been passed.");

    pySearchAlgorithm.def(
            "put_feature",
            [](SearchAlgorithm& self, py::object const& feature) { throwOnError(self.putFeature(Python::featuresFromPython(feature))); },
            py::arg("feature_vector"),
            "Pass a single feature as a numpy array of shape [F] or [1, F].\n\n"
            "It can also be a contiguous float32 tensor in CUDA memory that supports DLPack, e.g. of PyTorch.\n"
            "It is only copied to the host if it is needed there, and must not be changed until the segment is finished.");

    pySearchAlgorithm.def(
            "put_features",
            [](SearchAlgorithm& self, py::object const& features) { throwOnError(self.putFeatures(Python::featuresFromPython(features))); },
            py::arg("feature_array"),
            "Pass multiple features as a numpy array of shape [T, F] or [1, T, F], or as a tensor in CUDA memory\n"
            "as in `put_feature()`.");

    pySearchAlgorithm.def(
            "get_current_best_traceback",
            [](SearchAlgorithm& self) { return valueOrThrow(self.getCurrentBestTraceback()); },
            "Get the best traceback given all features that have been passed thus far.");

    pySearchAlgorithm.def(
            "get_common_prefix",
            [](SearchAlgorithm& self) { return valueOrThrow(self.getCommonPrefix()); },
            "Get the stable traceback given all features that have been passed thus far.");

    pySearchAlgorithm.def(
            "cut_traces_before_common_prefix",
            [](SearchAlgorithm& self) { throwOnError(self.cutTracesBeforeCommonPrefix()); },
            "Drop the search history before the result of the last `get_common_prefix()`, so that it stays bounded in\n"
            "long segments. Afterwards, tracebacks of this segment only contain the words after that prefix.\n"
            "For the rest of the segment, the entries of `get_current_n_best_list()` only reach back to that prefix,\n"
            "and their times are shifted by its time.");

    pySearchAlgorithm.def(
            "get_current_n_best_list",
            [](SearchAlgorithm& self, size_t n) { return valueOrThrow(self.getCurrentNBestList(n)); },
            py::arg("n"),
            "Get a n-best list of tracebacks given all features that have been passed thus far.");

    pySearchAlgorithm.def(
            "recognize_segment",
            [](SearchAlgorithm& self, py::object const& features, std::string const& name) {
                return valueOrThrow(self.recognizeSegment(Python::featuresFromPython(features), name));
            },
            py::arg("features"),
            py::arg("name") = "",
            "Convenience function to start a segment, pass all the features as in `put_features()`, finish the segment, and return the recognition result.\n\n"
            "The optional `name` is only used to identify the segment in the log, as in\n"
            "`enter_segment()`.");

    pySearchAlgorithm.def(
            "recognize_segment_n_best",
            [](SearchAlgorithm& self, py::object const& features, size_t n, std::string const& name) {
                return valueOrThrow(self.recognizeSegmentNBest(Python::featuresFromPython(features), n, name));
            },
            py::arg("features"),
            py::arg("n"),
            py::arg("name") = "",
            "Convenience function to start a segment, pass all the features as in `put_features()`, finish the segment, and return a n-best list of results.\n\n"
            "The optional `name` is only used to identify the segment in the log, as in\n"
            "`enter_segment()`.");

    pySearchAlgorithm.def(
            "model_combination",
            &SearchAlgorithm::modelCombination,
            py::return_value_policy::reference_internal,
            "Return the model combination used by the search.");

    /*
     * ================================
     * === Batched Search Algorithm ===
     * ================================
     */
    py::class_<BatchedSearchAlgorithm>(module, "BatchedSearchAlgorithm", "Recognition of several segments at the same time.")
            .def(py::init([](const Core::Configuration& config) { return valueOrThrow(BatchedSearchAlgorithm::create(config)); }), py::arg("config"))
            .def("max_active_segments", &BatchedSearchAlgorithm::maxActiveSegments)
            .def("add_segment", [](BatchedSearchAlgorithm& self, std::string const& name) { return valueOrThrow(self.addSegment(name)); }, py::arg("name") = "")
            .def("put_features", [](BatchedSearchAlgorithm& self, size_t segment, py::object const& features) { throwOnError(self.putFeatures(segment, Python::featuresFromPython(features))); }, py::arg("segment"), py::arg("feature_array"))
            .def("signal_no_more_features", [](BatchedSearchAlgorithm& self, size_t segment) { throwOnError(self.signalNoMoreFeatures(segment)); }, py::arg("segment"))
            .def("add_segments", [](BatchedSearchAlgorithm& self, py::object const& features, std::vector<size_t> const& lengths) { return valueOrThrow(self.addSegments(Python::featuresFromPython(features), lengths)); }, py::arg("feature_array"), py::arg("lengths"), "Add complete segments from padded features of shape [B, T, F], of which segment i has lengths[i] frames. Adds either all segments or none.")
            .def("decode_step", [](BatchedSearchAlgorithm& self) { return valueOrThrow(self.decodeStep()); })
            .def("is_finished", &BatchedSearchAlgorithm::isFinished, py::arg("segment"))
            .def("get_current_best_traceback", &BatchedSearchAlgorithm::getCurrentBestTraceback, py::arg("segment"))
            .def("remove_segment", &BatchedSearchAlgorithm::removeSegment, py::arg("segment"));
}
