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

#include "Corpus.hh"

#include <optional>
#include <string>

#include <Bliss/CorpusDescription.hh>
#include <Bliss/CorpusKey.hh>
#include <Bliss/CorpusParser.hh>
#include <Speech/CorpusVisitor.hh>
#include <Speech/DataExtractor.hh>
#include <Speech/Module.hh>

PYBIND11_DECLARE_HOLDER_TYPE(T, Core::Ref<T>, true);

// Publicist class that exposes protected CorpusVisitor callbacks to pybind11.
class PublicCorpusVisitor : public Speech::CorpusVisitor {
public:
    using Speech::CorpusVisitor::CorpusVisitor;
    using Speech::CorpusVisitor::enterCorpus;
    using Speech::CorpusVisitor::enterRecording;
    using Speech::CorpusVisitor::leaveCorpus;
    using Speech::CorpusVisitor::leaveRecording;
    using Speech::CorpusVisitor::visitSegment;
    using Speech::CorpusVisitor::visitSpeechSegment;
};

// Trampoline class that forwards virtual C++ callbacks to overrides on Python
// subclasses of SpeechCorpusVisitor.
class PyCorpusVisitor : public Speech::CorpusVisitor {
public:
    using Speech::CorpusVisitor::CorpusVisitor;
    void enterCorpus(Bliss::Corpus* corpus) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "enter_corpus", enterCorpus, corpus);
    }
    void leaveCorpus(Bliss::Corpus* corpus) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "leave_corpus", leaveCorpus, corpus);
    }
    void enterRecording(Bliss::Recording* recording) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "enter_recording", enterRecording, recording);
    }
    void leaveRecording(Bliss::Recording* recording) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "leave_recording", leaveRecording, recording);
    }
    void visitSegment(Bliss::Segment* segment) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "visit_segment", visitSegment, segment);
    }
    void visitSpeechSegment(Bliss::SpeechSegment* segment) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusVisitor, "visit_speech_segment", visitSpeechSegment, segment);
    }
};

class PyCorpusProcessor : public Speech::CorpusProcessor {
public:
    PyCorpusProcessor(const Core::Configuration& c)
            : Core::Component(c), Speech::CorpusProcessor(c) {}
    void enterCorpus(Bliss::Corpus* c) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "enter_corpus", enterCorpus, c);
    }
    void leaveCorpus(Bliss::Corpus* c) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "leave_corpus", leaveCorpus, c);
    }
    void enterRecording(Bliss::Recording* r) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "enter_recording", enterRecording, r);
    }
    void leaveRecording(Bliss::Recording* r) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "leave_recording", leaveRecording, r);
    }
    void enterSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "enter_segment", enterSegment, s);
    }
    void processSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "process_segment", processSegment, s);
    }
    void leaveSegment(Bliss::Segment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "leave_segment", leaveSegment, s);
    }
    void enterSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "enter_speech_segment", enterSpeechSegment, s);
    }
    void processSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "process_speech_segment", processSpeechSegment, s);
    }
    void leaveSpeechSegment(Bliss::SpeechSegment* s) override {
        PYBIND11_OVERRIDE_NAME(void, Speech::CorpusProcessor, "leave_speech_segment", leaveSpeechSegment, s);
    }
};

namespace {

// Publicist class that exposes the protected DataExtractor::dataSource.
class DataSourceOfExtractor : public Speech::DataExtractor {
public:
    using Speech::DataExtractor::dataSource;
};

}  // namespace

void signOnProcessor(Speech::CorpusVisitor& visitor, Speech::CorpusProcessor& processor) {
    if (visitor.isSignedOn(&processor)) {
        throw py::value_error("sign_on: the processor is already signed on to this visitor");
    }
    if (auto* extractor = dynamic_cast<Speech::DataExtractor*>(&processor)) {
        if (visitor.isSignedOn((extractor->*(&DataSourceOfExtractor::dataSource))())) {
            throw py::value_error("sign_on: the data source of this extractor is already signed on to this visitor");
        }
    }
    processor.signOn(visitor);
}

void bindCorpus(py::module_& m) {
    // Register every class and enum before defining any method: pybind11 writes a signature when .def() runs, and
    // names a parameter or return type by its Python class only if that class is registered by then (otherwise by its
    // C++ name, which type checkers and pybind11-stubgen cannot resolve). The sign_on(DataSource) overload of
    // SpeechCorpusVisitor is defined in Flow.cc, where DataSource is registered.
    py::class_<Bliss::NamedCorpusEntity>                           namedCorpusEntity(m, "NamedCorpusEntity");
    py::class_<Bliss::ParentEntity, Bliss::NamedCorpusEntity>      parentEntity(m, "ParentEntity");
    py::class_<Bliss::Speaker, Bliss::NamedCorpusEntity>           speaker(m, "Speaker");
    py::class_<Bliss::AcousticCondition, Bliss::NamedCorpusEntity> acousticCondition(m, "AcousticCondition");
    py::class_<Bliss::CorpusSection, Bliss::ParentEntity>          corpusSection(m, "CorpusSection");
    py::class_<Bliss::Corpus, Bliss::CorpusSection>                corpus(m, "Corpus");
    py::class_<Bliss::Recording, Bliss::CorpusSection>             recording(m, "Recording");
    py::class_<Bliss::Segment, Bliss::ParentEntity>                segment(m, "Segment");
    py::class_<Bliss::SpeechSegment, Bliss::Segment>               speechSegment(m, "SpeechSegment");
    py::class_<Bliss::SegmentVisitor>                              segmentVisitor(m, "SegmentVisitor");
    py::class_<Bliss::CorpusVisitor, Bliss::SegmentVisitor>        blissCorpusVisitor(m, "BlissCorpusVisitor");
    py::class_<Bliss::CorpusDescription>                           corpusDescription(m, "CorpusDescription");
    py::class_<Core::StringExpression>                             stringExpression(m, "StringExpression");

    py::class_<Bliss::CorpusKey, Core::Ref<Bliss::CorpusKey>> corpusKey(
            m, "CorpusKey",
            "A key built from corpus names by the expression in its \"template\" parameter, e.g. \"<corpus-0>_<speaker>\". "
            "Sign it on to a SpeechCorpusVisitor, which sets the variables (corpus-0, recording-index, segment, speaker, "
            "...) during the traversal; resolve() then gives the key for the current segment.");

    py::class_<Bliss::CorpusDescriptionParser> corpusDescriptionParser(m, "CorpusDescriptionParser");

    py::class_<Speech::CorpusVisitor, Bliss::CorpusVisitor, PyCorpusVisitor> speechCorpusVisitor(
            m, "SpeechCorpusVisitor", py::multiple_inheritance(),
            "Drives corpus traversal and the processors and data sources signed on to it. Override enter_corpus, enter_recording, visit_speech_segment, ... in a subclass; call the base method to keep driving the signed-on processors. The Corpus, Recording and Segment objects passed to the callbacks are owned by the corpus parser and are only valid during the call: copy what you need (name(), orth(), start(), ...) instead of storing the object.");

    py::class_<Speech::CorpusProcessor, PyCorpusProcessor> corpusProcessor(
            m, "CorpusProcessor",
            "Base class for algorithms driven by a SpeechCorpusVisitor; override its callbacks in a subclass and call sign_on(visitor). The Corpus, Recording and Segment objects passed to the callbacks are owned by the corpus parser and are only valid during the call: copy what you need instead of storing the object.");

    py::enum_<Bliss::Speaker::Gender>(speaker, "Gender")
            .value("unknown", Bliss::Speaker::Gender::unknown)
            .value("male", Bliss::Speaker::Gender::male)
            .value("female", Bliss::Speaker::Gender::female)
            .value("num_genders", Bliss::Speaker::Gender::nGenders)
            .export_values();

    py::enum_<Bliss::Segment::Type>(segment, "Type")
            .value("type_speech", Bliss::Segment::Type::typeSpeech)
            .value("type_other", Bliss::Segment::Type::typeOther)
            .value("num_types", Bliss::Segment::Type::nTypes)
            .export_values();

    namedCorpusEntity
            .def("parent", &Bliss::NamedCorpusEntity::parent, py::return_value_policy::reference_internal)
            .def("set_parent", &Bliss::NamedCorpusEntity::setParent, py::keep_alive<1, 2>(), py::arg("parent"))
            .def("name", &Bliss::NamedCorpusEntity::name, py::return_value_policy::reference_internal)
            .def("full_name", &Bliss::NamedCorpusEntity::fullName)
            .def(
                    "set_name",
                    [](Bliss::NamedCorpusEntity& self, const std::string& name) {
                        // NamedCorpusEntity::setName requires both and aborts otherwise. "ANONYMOUS" is the value of the
                        // private NamedCorpusEntity::anonymous, the name of an unnamed entity.
                        if (name == "ANONYMOUS") {
                            throw py::value_error("set_name: ANONYMOUS is reserved for unnamed entities");
                        }
                        if (!name.empty() && (name.front() == '/' || name.back() == '/')) {
                            throw py::value_error("set_name: a name must not start or end with '/'");
                        }
                        self.setName(name);
                    },
                    py::arg("name"), "Raises ValueError for \"ANONYMOUS\" or a name that starts or ends with '/'.")
            .def("set_remove_prefix", &Bliss::NamedCorpusEntity::setRemovePrefix, py::arg("prefix"))
            .def("is_anonymous", &Bliss::NamedCorpusEntity::isAnonymous);

    speaker
            .def(py::init<Bliss::ParentEntity*>(), py::keep_alive<1, 2>(), py::arg("parent"))
            .def("gender", &Bliss::Speaker::gender)
            .def("set_parent", &Bliss::Speaker::setParent, py::keep_alive<1, 2>(), py::arg("parent"));

    acousticCondition
            .def(py::init<Bliss::ParentEntity*>(), py::keep_alive<1, 2>(), py::arg("parent"))
            .def("set_parent", &Bliss::AcousticCondition::setParent, py::keep_alive<1, 2>(), py::arg("parent"));

    parentEntity
            .def("is_name_reserved", &Bliss::ParentEntity::isNameReserved, py::arg("name"))
            .def(
                    "reserve_name",
                    [](Bliss::ParentEntity& self, const std::string& name) {
                        if (self.isNameReserved(name)) {
                            throw py::value_error("reserve_name: the name '" + name + "' is already reserved");
                        }
                        self.reserveName(name);
                    },
                    py::arg("name"), "Raises ValueError if the name is already reserved.");

    corpusSection
            .def(py::init<Bliss::CorpusSection*>(), py::keep_alive<1, 2>(), py::arg("parent"))
            .def("parent", &Bliss::CorpusSection::parent, py::return_value_policy::reference_internal)
            .def("level", &Bliss::CorpusSection::level)
            .def("speaker", &Bliss::CorpusSection::speaker, py::return_value_policy::reference_internal, py::arg("name"))
            .def("default_speaker", &Bliss::CorpusSection::defaultSpeaker, py::return_value_policy::reference_internal)
            .def("condition", &Bliss::CorpusSection::condition, py::return_value_policy::reference_internal, py::arg("name"))
            .def("default_condition", &Bliss::CorpusSection::defaultCondition, py::return_value_policy::reference_internal);

    corpus
            .def(py::init<Bliss::Corpus*>(), py::keep_alive<1, 2>(), py::arg("parent"));

    recording
            .def(py::init<Bliss::Corpus*>(), py::keep_alive<1, 2>(), py::arg("corpus").none(false))
            .def("audio", &Bliss::Recording::audio, py::return_value_policy::reference_internal)
            .def("set_audio", &Bliss::Recording::setAudio, py::arg("audio"))
            .def("video", &Bliss::Recording::video, py::return_value_policy::reference_internal)
            .def("set_video", &Bliss::Recording::setVideo, py::arg("video"))
            .def("duration", &Bliss::Recording::duration)
            .def("set_duration", &Bliss::Recording::setDuration, py::arg("duration"));

    segment
            .def(py::init<Bliss::Segment::Type, Bliss::Recording*>(), py::keep_alive<1, 3>(), py::arg("type"), py::arg("recording").none(false))
            .def("recording", &Bliss::Segment::recording, py::return_value_policy::reference_internal)
            .def("set_recording", &Bliss::Segment::setRecording, py::keep_alive<1, 2>(), py::arg("recording"))
            .def("parent", &Bliss::Segment::parent, py::return_value_policy::reference_internal)
            .def("type", &Bliss::Segment::type)
            .def("set_type", &Bliss::Segment::setType, py::arg("type"))
            .def("start", &Bliss::Segment::start)
            .def("set_start", &Bliss::Segment::setStart, py::arg("start"))
            .def("end", &Bliss::Segment::end)
            .def("set_end", &Bliss::Segment::setEnd, py::arg("end"))
            .def("track", &Bliss::Segment::track)
            .def("set_track", &Bliss::Segment::setTrack, py::arg("track"))
            .def("condition", &Bliss::Segment::condition, py::return_value_policy::reference_internal)
            .def("set_condition", &Bliss::Segment::setCondition, py::keep_alive<1, 2>(), py::arg("condition"))
            .def("accept", &Bliss::Segment::accept, py::arg("visitor"));

    speechSegment
            .def(py::init<Bliss::Recording*>(), py::keep_alive<1, 2>(), py::arg("recording").none(false))
            .def("orth", &Bliss::SpeechSegment::orth, py::return_value_policy::reference_internal)
            .def("set_orth", [](Bliss::SpeechSegment& self, const std::string& o) { self.setOrth(Bliss::Orthography::fromRaw(o).str()); }, py::arg("orth"))
            .def("left_context_orth", &Bliss::SpeechSegment::leftContextOrth, py::return_value_policy::reference_internal)
            .def("set_left_context_orth", [](Bliss::SpeechSegment& self, const std::string& o) { self.setLeftContextOrth(Bliss::Orthography::fromRaw(o).str()); }, py::arg("orth"))
            .def("right_context_orth", &Bliss::SpeechSegment::rightContextOrth, py::return_value_policy::reference_internal)
            .def("set_right_context_orth", [](Bliss::SpeechSegment& self, const std::string& o) { self.setRightContextOrth(Bliss::Orthography::fromRaw(o).str()); }, py::arg("orth"))
            .def("speaker", &Bliss::SpeechSegment::speaker, py::return_value_policy::reference_internal)
            .def("set_speaker", &Bliss::SpeechSegment::setSpeaker, py::keep_alive<1, 2>(), py::arg("speaker"))
            .def("accept", &Bliss::SpeechSegment::accept, py::arg("visitor"));

    segmentVisitor
            .def("visit_segment", &Bliss::SegmentVisitor::visitSegment, py::arg("segment"))
            .def("visit_speech_segment", &Bliss::SegmentVisitor::visitSpeechSegment, py::arg("segment"));

    blissCorpusVisitor
            .def("enter_recording", &Bliss::CorpusVisitor::enterRecording, py::arg("recording"))
            .def("leave_recording", &Bliss::CorpusVisitor::leaveRecording, py::arg("recording"))
            .def("enter_corpus", &Bliss::CorpusVisitor::enterCorpus, py::arg("corpus"))
            .def("leave_corpus", &Bliss::CorpusVisitor::leaveCorpus, py::arg("corpus"));

    corpusDescription
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def("file", &Bliss::CorpusDescription::file, py::return_value_policy::reference_internal)
            .def("accept", &Bliss::CorpusDescription::accept, py::arg("visitor"))
            .def("total_segment_count", &Bliss::CorpusDescription::totalSegmentCount)
            .def_readonly_static("param_filename", &Bliss::CorpusDescription::paramFilename)
            .def_readonly_static("param_allow_empty_whitelist", &Bliss::CorpusDescription::paramAllowEmptyWhitelist)
            .def_readonly_static("param_encoding", &Bliss::CorpusDescription::paramEncoding)
            .def_readonly_static("param_partition", &Bliss::CorpusDescription::paramPartition)
            .def_readonly_static("param_partition_selection", &Bliss::CorpusDescription::paramPartitionSelection)
            .def_readonly_static("param_skip_first_segments", &Bliss::CorpusDescription::paramSkipFirstSegments)
            .def_readonly_static("param_segments_to_skip", &Bliss::CorpusDescription::paramSegmentsToSkip)
            .def_readonly_static("param_recording_based_partition", &Bliss::CorpusDescription::paramRecordingBasedPartition)
            .def_readonly_static("param_segment_order", &Bliss::CorpusDescription::paramSegmentOrder)
            .def_readonly_static("param_segment_order_lookup_name", &Bliss::CorpusDescription::paramSegmentOrderLookupName)
            .def_readonly_static("param_segment_order_shuffle", &Bliss::CorpusDescription::paramSegmentOrderShuffle)
            .def_readonly_static("param_segment_order_shuffle_seed", &Bliss::CorpusDescription::paramSegmentOrderShuffleSeed)
            .def_readonly_static("param_segment_order_sort_by_time_length", &Bliss::CorpusDescription::paramSegmentOrderSortByTimeLength)
            .def_readonly_static("param_segment_order_sort_by_time_length_chunk_size", &Bliss::CorpusDescription::paramSegmentOrderSortByTimeLengthChunkSize)
            .def_readonly_static("param_python_segment_order", &Bliss::CorpusDescription::paramPythonSegmentOrder)
            .def_readonly_static("param_python_segment_order_mod_path", &Bliss::CorpusDescription::paramPythonSegmentOrderModPath)
            .def_readonly_static("param_python_segment_order_mod_name", &Bliss::CorpusDescription::paramPythonSegmentOrderModName)
            .def_readonly_static("param_python_segment_order_config", &Bliss::CorpusDescription::paramPythonSegmentOrderConfig);

    stringExpression
            .def(py::init<>())
            .def(py::init([](std::string const& expression, std::string const& openTag, std::string const& closeTag) {
                     if (openTag.empty() or closeTag.empty()) {
                         throw py::value_error("StringExpression: open_tag and close_tag must not be empty");
                     }
                     Core::StringExpression       result;
                     Core::StringExpressionParser parser(result, openTag, closeTag);
                     if (not parser.accept(expression)) {
                         throw py::value_error("StringExpression: \"" + expression + "\" has an unclosed or empty variable");
                     }
                     return result;
                 }),
                 py::arg("expression"), py::arg("open_tag") = "$(", py::arg("close_tag") = ")",
                 "Parse `expression`, in which variables are written open_tag + name + close_tag, e.g. \"$(corpus)/$(segment)\".")
            .def("is_constant", &Core::StringExpression::isConstant)
            .def("has_variable", &Core::StringExpression::hasVariable, py::arg("name"))
            .def(
                    "value", [](Core::StringExpression const& self, bool ignoreUnknownParameters) -> std::optional<std::string> {
                        // Core::StringExpression::value returns the string through an output parameter
                        std::string result;
                        if (not self.value(result, ignoreUnknownParameters)) {
                            return std::nullopt;
                        }
                        return result;
                    },
                    py::arg("ignore_unknown_parameters") = false, "The expression with its variables replaced, or None if a variable has no value. With "
                                                                  "ignore_unknown_parameters, such variables are kept as $(name) instead.")
            .def("set_variable", &Core::StringExpression::setVariable, py::arg("name"), py::arg("value"))
            .def("set_variables", &Core::StringExpression::setVariables, py::arg("config"))
            .def("clear", (bool(Core::StringExpression::*)(const std::string&)) & Core::StringExpression::clear, py::arg("name"))
            .def("clear", (void(Core::StringExpression::*)()) & Core::StringExpression::clear);

    corpusKey
            .def(py::init([](const Core::Configuration& config) {
                     // CorpusKey's constructor ends the process with criticalError on an empty template
                     if (Bliss::CorpusKey::paramTemplate(config).empty()) {
                         throw py::value_error("CorpusKey: parameter \"template\" is empty or not set, e.g. \"<corpus-0>_<speaker>\"");
                     }
                     return Core::Ref<Bliss::CorpusKey>(new Bliss::CorpusKey(config));
                 }),
                 py::arg("config"))
            .def_readonly_static("open_tag", &Bliss::CorpusKey::openTag)
            .def_readonly_static("close_tag", &Bliss::CorpusKey::closeTag)
            .def(
                    "resolve", [](Bliss::CorpusKey const& self) {
                        // CorpusKey::resolve ends the process with criticalError when a variable is not set
                        std::string result;
                        if (!self.value(result)) {
                            throw py::value_error("CorpusKey: the template has variables without a value; resolve() works during a corpus traversal");
                        }
                        return result;
                    },
                    "The key for the current corpus position. Raises ValueError outside a traversal, when the template's variables are not set.")
            .def_readonly_static("param_template", &Bliss::CorpusKey::paramTemplate);

    corpusDescriptionParser
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def("accept", &Bliss::CorpusDescriptionParser::accept, py::arg("filename"), py::arg("visitor"))
            .def_readonly_static("param_audio_dir", &Bliss::CorpusDescriptionParser::paramAudioDir)
            .def_readonly_static("param_video_dir", &Bliss::CorpusDescriptionParser::paramVideoDir)
            .def_readonly_static("param_remove_corpus_name_prefix", &Bliss::CorpusDescriptionParser::paramRemoveCorpusNamePrefix)
            .def_readonly_static("param_capitalize_transcriptions", &Bliss::CorpusDescriptionParser::paramCaptializeTranscriptions)
            .def_readonly_static("param_gemenize_transcriptions", &Bliss::CorpusDescriptionParser::paramGemenizeTranscriptions)
            .def_readonly_static("param_progress", &Bliss::CorpusDescriptionParser::paramProgress);

    speechCorpusVisitor
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def("enter_corpus", &PublicCorpusVisitor::enterCorpus, py::arg("corpus"))
            .def("leave_corpus", &PublicCorpusVisitor::leaveCorpus, py::arg("corpus"))
            .def("enter_recording", &PublicCorpusVisitor::enterRecording, py::arg("recording"))
            .def("leave_recording", &PublicCorpusVisitor::leaveRecording, py::arg("recording"))
            .def("visit_segment", &PublicCorpusVisitor::visitSegment, py::arg("segment"))
            .def("visit_speech_segment", &PublicCorpusVisitor::visitSpeechSegment, py::arg("segment"))
            .def(
                    "sign_on",
                    [](Speech::CorpusVisitor& self, Speech::CorpusProcessor& processor) { signOnProcessor(self, processor); },
                    py::arg("processor"), py::keep_alive<1, 2>(),
                    "Same as processor.sign_on(visitor). Raises ValueError if the processor is already signed on.")
            .def(
                    "sign_on",
                    [](Speech::CorpusVisitor& self, Core::Ref<Bliss::CorpusKey> corpusKey) {
                        if (self.isSignedOn(corpusKey)) {
                            throw py::value_error("sign_on: the corpus key is already signed on to this visitor");
                        }
                        self.signOn(corpusKey);
                    },
                    py::arg("corpus_key").none(false), py::keep_alive<1, 2>(),
                    "Raises ValueError if the corpus key is already signed on.");

    corpusProcessor
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def(
                    "sign_on", [](Speech::CorpusProcessor& self, Speech::CorpusVisitor& visitor) { signOnProcessor(visitor, self); },
                    py::keep_alive<2, 1>(), py::arg("visitor"), "Raises ValueError if the processor is already signed on.")
            .def("enter_corpus", &Speech::CorpusProcessor::enterCorpus, py::arg("corpus"))
            .def("leave_corpus", &Speech::CorpusProcessor::leaveCorpus, py::arg("corpus"))
            .def("enter_recording", &Speech::CorpusProcessor::enterRecording, py::arg("recording"))
            .def("leave_recording", &Speech::CorpusProcessor::leaveRecording, py::arg("recording"))
            .def("enter_segment", &Speech::CorpusProcessor::enterSegment, py::arg("segment"))
            .def("process_segment", &Speech::CorpusProcessor::processSegment, py::arg("segment"))
            .def("leave_segment", &Speech::CorpusProcessor::leaveSegment, py::arg("segment"))
            .def("enter_speech_segment", &Speech::CorpusProcessor::enterSpeechSegment, py::arg("segment"))
            .def("process_speech_segment", &Speech::CorpusProcessor::processSpeechSegment, py::arg("segment"))
            .def("leave_speech_segment", &Speech::CorpusProcessor::leaveSpeechSegment, py::arg("segment"));
}
