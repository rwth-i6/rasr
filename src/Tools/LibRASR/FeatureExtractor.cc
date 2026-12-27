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
#include "Corpus.hh"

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

// Trampoline class that forwards every overridable virtual of FeatureExtractor (its own and those inherited from
// DataExtractor and CorpusProcessor) to overrides on Python subclasses. signOn is left out: it wires the extractor
// and its network into the visitor and is not a callback.
class PyFeatureExtractor : public Speech::FeatureExtractor {
public:
    PyFeatureExtractor(const Core::Configuration& c)
            : Core::Component(c), Speech::FeatureExtractor(c) {}
    void enterCorpus(Bliss::Corpus* c) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "enter_corpus", enterCorpus, c);
    }
    void leaveCorpus(Bliss::Corpus* c) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "leave_corpus", leaveCorpus, c);
    }
    void enterRecording(Bliss::Recording* r) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "enter_recording", enterRecording, r);
    }
    void leaveRecording(Bliss::Recording* r) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "leave_recording", leaveRecording, r);
    }
    void enterSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "enter_segment", enterSegment, s);
    }
    void processSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "process_segment", processSegment, s);
    }
    void leaveSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "leave_segment", leaveSegment, s);
    }
    void enterSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "enter_speech_segment", enterSpeechSegment, s);
    }
    void processSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "process_speech_segment", processSpeechSegment, s);
    }
    void leaveSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "leave_speech_segment", leaveSpeechSegment, s);
    }
    void setFeatureDescription(const Mm::FeatureDescription& description) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "set_feature_description", setFeatureDescription, description);
    }
    void processFeature(Core::Ref<const Speech::Feature> feature) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::FeatureExtractor, "process_feature", processFeature, feature);
    }
};

void bindFeatureExtractor(py::module_& m) {
    py::class_<Mm::FeatureDescription>(m, "FeatureDescription")
            .def(py::init<const std::string&>(), py::arg("name"))
            .def("num_streams", &Mm::FeatureDescription::nStreams)
            .def("verify_number_of_streams", &Mm::FeatureDescription::verifyNumberOfStreams, py::arg("expected_number"), py::arg("critical") = false)
            .def_readonly_static("default_name", &Mm::FeatureDescription::defaultName)
            .def_readonly_static("dimension_attribute", &Mm::FeatureDescription::nameDimension)
            .def_readonly_static("port_name_attribute", &Mm::FeatureDescription::namePortName);

    // DataExtractor is not bound: nothing takes or returns one, and a FeatureExtractor subclass that overrides
    // process_segment covers it (raw Flow data through data_source()). FeatureExtractor is therefore registered
    // directly on CorpusProcessor, with DataExtractor's methods defined here.
    py::class_<Speech::FeatureExtractor, Speech::CorpusProcessor, PyFeatureExtractor>(
            m, "FeatureExtractor",
            "Corpus processor that runs the feature-extraction flow network on each segment and passes every feature to "
            "process_feature. Subclass it and override process_feature, set_feature_description, process_segment or the "
            "enter_*/leave_* callbacks. Overrides of the enter_*/leave_* callbacks and of process_speech_segment must call "
            "super(): the base methods initialize and finalize the network for each segment and log statistics. To work "
            "on raw Flow data or on other output ports than the main one, override process_segment and pull from "
            "data_source() with get_data/get_feature. The Segment passed to the callbacks is owned by the corpus parser "
            "and is only valid during the call; the Feature objects passed to process_feature are reference counted and "
            "may be kept.")
            // no load_from_file: Speech::DataSource looks up its main output in its constructor, so an empty network
            // ends the process
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def(
                    "sign_on", [](Speech::FeatureExtractor& self, Speech::CorpusVisitor& visitor) { signOnProcessor(visitor, self); },
                    py::keep_alive<2, 1>(), py::arg("visitor"),
                    "Sign the extractor and its data source on. Raises ValueError if either is already signed on.")
            .def("enter_corpus", &Speech::FeatureExtractor::enterCorpus, py::arg("corpus"))
            .def("leave_corpus", &Speech::FeatureExtractor::leaveCorpus, py::arg("corpus"))
            .def("enter_recording", &Speech::FeatureExtractor::enterRecording, py::arg("recording"))
            .def("leave_recording", &Speech::FeatureExtractor::leaveRecording, py::arg("recording"))
            .def("enter_segment", &Speech::FeatureExtractor::enterSegment, py::arg("segment"))
            .def("process_segment", &Speech::FeatureExtractor::processSegment, py::arg("segment"))
            .def("leave_segment", &Speech::FeatureExtractor::leaveSegment, py::arg("segment"))
            .def("enter_speech_segment", &Speech::FeatureExtractor::enterSpeechSegment, py::arg("segment"))
            .def("process_speech_segment", &Speech::FeatureExtractor::processSpeechSegment, py::arg("segment"))
            .def("leave_speech_segment", &Speech::FeatureExtractor::leaveSpeechSegment, py::arg("segment"))
            .def("process_feature", &PublicFeatureExtractor::processFeature, py::arg("feature"))
            .def("set_feature_description", &PublicFeatureExtractor::setFeatureDescription, py::arg("description"))
            .def(
                    "data_source", [](Speech::FeatureExtractor& self) { return (self.*(&PublicDataExtractor::dataSource))().get(); },
                    py::return_value_policy::reference_internal,
                    "The feature-extraction network (a DataSource). Valid as long as the extractor; set up for the current segment "
                    "inside process_segment, where other output ports than the main one can be pulled with get_feature/get_data.");
}
