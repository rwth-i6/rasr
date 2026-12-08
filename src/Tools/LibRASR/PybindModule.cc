#include <string>
#include <pybind11/pybind11.h>

#include <Python/AllophoneStateFsaBuilder.hh>
#include <Python/Configuration.hh>

#include "Corpus.hh"
#include "FeatureExtractor.hh"
#include "Flow.hh"
#include "LabelScorer.hh"
#include "Lexicon.hh"
#include "LibRASR.hh"
#include "Parameter.hh"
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
    bindParameters(m);
    bindCorpus(m);
    bindFlow(m);
    bindFeatureExtractor(m);
}
