/* Copyright 2025 RWTH Aachen University. All rights reserved.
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

#include "FeatureExtractor.hh"
#include <Speech/Module.hh>

PYBIND11_DECLARE_HOLDER_TYPE(T, Core::Ref<T>, true);

// Publicist class that exposes protected FeatureExtractor callbacks to pybind11.
class PublicFeatureExtractor : public Speech::FeatureExtractor {
public:
    using Speech::FeatureExtractor::processFeature;
    using Speech::FeatureExtractor::setFeatureDescription;
};

// Publicist class that exposes the protected DataExtractor::dataSource to pybind11.
class PublicDataExtractor : public Speech::DataExtractor {
public:
    using Speech::DataExtractor::dataSource;
};

// Trampoline class that forwards virtual C++ callbacks to overrides on Python
// subclasses of FeatureExtractor.
class PyFeatureExtractor : public Speech::FeatureExtractor {
public:
    PyFeatureExtractor(const Core::Configuration& c, bool loadFromFile = true)
            : Core::Component(c), Speech::FeatureExtractor(c, loadFromFile) {}
    void setFeatureDescription(const Mm::FeatureDescription& description) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "set_feature_description", setFeatureDescription, description);
    }
    void processFeature(Core::Ref<const Speech::Feature> feature) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "process_feature", processFeature, feature);
    }
    void processSegment(Bliss::Segment* segment) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "process_segment", processSegment, segment);
    }
};

void bindFeatureExtractor(py::module_& m) {
    py::class_<Mm::FeatureDescription>(m, "FeatureDescription")
            .def(py::init<const std::string&>())
            .def("num_streams", &Mm::FeatureDescription::nStreams)
            .def("verify_number_of_streams", &Mm::FeatureDescription::verifyNumberOfStreams, py::arg("expected_number"), py::arg("critical") = false)
            .def_readonly_static("default_name", &Mm::FeatureDescription::defaultName)
            .def_readonly_static("dimension_attribute", &Mm::FeatureDescription::nameDimension)
            .def_readonly_static("port_name_attribute", &Mm::FeatureDescription::namePortName);

    // No constructor: DataExtractor has no trampoline, so a Python subclass would be ignored by C++. Subclass
    // FeatureExtractor instead.
    py::class_<Speech::DataExtractor, Speech::CorpusProcessor>(m, "DataExtractor")
            .def("sign_on", &Speech::DataExtractor::signOn, py::keep_alive<2, 1>())
            .def("enter_corpus", &Speech::DataExtractor::enterCorpus)
            .def("leave_corpus", &Speech::DataExtractor::leaveCorpus)
            .def("enter_recording", &Speech::DataExtractor::enterRecording)
            .def("enter_segment", &Speech::DataExtractor::enterSegment)
            .def("leave_segment", &Speech::DataExtractor::leaveSegment)
            .def("process_segment", &Speech::DataExtractor::processSegment)
            .def(
                    "data_source", [](Speech::DataExtractor& self) { return (self.*(&PublicDataExtractor::dataSource))().get(); },
                    py::return_value_policy::reference_internal,
                    "The feature-extraction network (a DataSource). Valid as long as the extractor; set up for the current segment "
                    "inside process_segment, where other output ports than the main one can be pulled with get_feature/get_data.");

    py::class_<Speech::FeatureExtractor, Speech::DataExtractor, PyFeatureExtractor>(m, "FeatureExtractor",
                                                                                    "Corpus processor that runs the feature-extraction flow network on each segment and passes every feature to process_feature. Override set_feature_description, process_feature and process_segment in a subclass. The Segment passed to process_segment is owned by the corpus parser and is only valid during the call; the Feature objects passed to process_feature are reference counted and may be kept.")
            .def(py::init<const Core::Configuration&, bool>())
            .def("process_segment", &Speech::FeatureExtractor::processSegment)
            .def("process_feature", &PublicFeatureExtractor::processFeature)
            .def("set_feature_description", &PublicFeatureExtractor::setFeatureDescription);
}
