#include <string>
#include <pybind11/pybind11.h>

#include <Core/Status.hh>

#include <Python/AllophoneStateFsaBuilder.hh>
#include <Python/Configuration.hh>

#include "Corpus.hh"
#include "FeatureExtractor.hh"
#include "Flow.hh"
#include "LabelScorer.hh"
#include "Lexicon.hh"
#include "LibRASR.hh"
#include "Search.hh"
#include "Tokenizer.hh"

namespace py = pybind11;

PYBIND11_MODULE(librasr, m) {
    static DummyApplication app;

    m.doc() = "RASR python module";
    m.def(
            "init_logging",
            [](Core::Configuration const& config) {
                app.initLogging(config);
            },
            py::arg("config"),
            "Initialize RASR logging from config. Call directly after importing librasr, before creating other RASR objects.");

    py::enum_<Core::StatusCode>(m, "StatusCode")
            .value("OK", Core::StatusCode::Ok)
            .value("CANCELLED", Core::StatusCode::Cancelled)
            .value("UNKNOWN", Core::StatusCode::Unknown)
            .value("INVALID_ARGUMENT", Core::StatusCode::InvalidArgument)
            .value("DEADLINE_EXCEEDED", Core::StatusCode::DeadlineExceeded)
            .value("NOT_FOUND", Core::StatusCode::NotFound)
            .value("ALREADY_EXISTS", Core::StatusCode::AlreadyExists)
            .value("PERMISSION_DENIED", Core::StatusCode::PermissionDenied)
            .value("RESOURCE_EXHAUSTED", Core::StatusCode::ResourceExhausted)
            .value("FAILED_PRECONDITION", Core::StatusCode::FailedPrecondition)
            .value("ABORTED", Core::StatusCode::Aborted)
            .value("OUT_OF_RANGE", Core::StatusCode::OutOfRange)
            .value("UNIMPLEMENTED", Core::StatusCode::Unimplemented)
            .value("INTERNAL", Core::StatusCode::Internal)
            .value("UNAVAILABLE", Core::StatusCode::Unavailable)
            .value("DATA_LOSS", Core::StatusCode::DataLoss)
            .value("UNAUTHENTICATED", Core::StatusCode::Unauthenticated)
            .value("INVALID_FILE_FORMAT", Core::StatusCode::InvalidFileFormat);

    py::class_<Core::Status>(m, "Status", "Result of an operation that can fail: OK, or an error code with a message.")
            .def(py::init<>(), "Create an OK status.")
            .def(py::init<Core::StatusCode, std::string>(), py::arg("code"), py::arg("message"), "Create a status with the given code and message.")
            .def("ok", &Core::Status::ok)
            .def("code", &Core::Status::code)
            .def("message", &Core::Status::message)
            .def("__repr__", [](Core::Status const& self) {
                return "Status(" + (self.ok() ? Core::statusCodeToString(self.code()) : self.message()) + ")";
            });

    py::class_<Core::Configuration> baseConfigClass(m, "_BaseConfig");
    baseConfigClass.def("enable_logging", &Core::Configuration::enableLogging)
            .def("set_from_file", static_cast<bool (Core::Configuration::*)(std::string const&)>(&Core::Configuration::setFromFile))
            .def("get_selection", &Core::Configuration::getSelection)
            .def("get_name", &Core::Configuration::getName)
            .def("set_selection", &Core::Configuration::setSelection)
            .def("resolve", static_cast<std::string (Core::Configuration::*)(std::string const& value) const>(&Core::Configuration::resolve))
            .def("__getitem__", [](Core::Configuration const& self, std::string const& parameter) {
                std::string value;
                if (self.get(parameter, value)) {
                    return std::optional<std::string>(value);
                }
                else {
                    return std::optional<std::string>();
                }
            });

    py::class_<PyConfiguration> pyRasrConfig(m, "Configuration", baseConfigClass);
    pyRasrConfig.def(py::init<>())
            .def(py::init<PyConfiguration const&>())
            .def(py::init<PyConfiguration const&, std::string const&>())
            .def("set", &PyConfiguration::set);

    py::class_<AllophoneStateFsaBuilder> pyFsaBuilder(m, "AllophoneStateFsaBuilder");
    pyFsaBuilder.def(py::init<const Core::Configuration&>());
    pyFsaBuilder.def("get_orthography_by_segment_name", &AllophoneStateFsaBuilder::getOrthographyBySegmentName);
    pyFsaBuilder.def("build_by_orthography", &AllophoneStateFsaBuilder::buildByOrthography);
    pyFsaBuilder.def("build_by_segment_name", &AllophoneStateFsaBuilder::buildBySegmentName);

    bindLabelScorer(m);
    bindLexicon(m);
    bindSearchAlgorithm(m);
    bindTokenizer(m);
    bindCorpus(m);
    bindFlow(m);
    bindFeatureExtractor(m);
}
