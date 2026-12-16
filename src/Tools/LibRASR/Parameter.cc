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

#include "Parameter.hh"

#include <string>
#include <vector>

#include <pybind11/stl.h>

#include <Core/Choice.hh>
#include <Core/Configuration.hh>
#include <Core/Parameter.hh>

namespace {

const char* const callDoc =
        "Value of this parameter in `config`, or its default if it is not set. `config` must be selected to the "
        "component that owns the parameter, e.g. `Configuration(config, \"corpus\")` for a `CorpusDescription` "
        "parameter. Raises ValueError if the configured value is not valid for this parameter.";

// Publicist class that exposes the protected parseString of a parameter class to the bindings.
template<class P>
struct ParameterAccess : public P {
    using P::parseString;
};

/*
 * Parse `text` the way RASR does when reading `parameter` from a configuration, but raise
 * ValueError where RASR would report an error and substitute the default.
 */
template<class P, class Value>
Value parseOrThrow(P const& parameter, std::string const& text) {
    Value value;
    if (!(parameter.*(&ParameterAccess<P>::parseString))(text, value) || !parameter.isValid(value)) {
        throw py::value_error("invalid value \"" + text + "\" for parameter \"" + parameter.name() + "\"");
    }
    return value;
}

/*
 * Bind a parameter class derived from Core::Parameter<T>. `toPython` converts a value of the
 * parameter to what Python receives, e.g. a choice index to its identifier.
 */
template<class P, class ToPython>
py::class_<P> bindScalarParameter(py::module_& m, const char* name, ToPython toPython) {
    using Value = typename P::Value;
    py::class_<P> parameter(m, name);
    parameter
            .def_property_readonly("name", &P::name)
            .def_property_readonly("short_description", &P::getShortDescription)
            .def_property_readonly("default_value", [toPython](P const& self) { return toPython(self, self.defaultValue()); })
            .def(
                    "__call__",
                    [toPython](P const& self, Core::Configuration const& config) {
                        std::string text;
                        if (!config.get(self.name(), text)) {
                            return toPython(self, self.defaultValue());
                        }
                        return toPython(self, parseOrThrow<P, Value>(self, text));
                    },
                    py::arg("config"),
                    callDoc);
    return parameter;
}

/*
 * Bind a parameter class derived from Core::VectorParameter<T>. These have no default; RASR
 * uses an empty vector when they are not set.
 */
template<class P>
void bindVectorParameter(py::module_& m, const char* name) {
    using Vector = typename P::Vector;
    py::class_<P>(m, name)
            .def_property_readonly("name", &P::name)
            .def_property_readonly("short_description", &P::getShortDescription)
            .def_property_readonly("default_value", [](P const&) { return Vector(); })
            .def(
                    "__call__",
                    [](P const& self, Core::Configuration const& config) {
                        std::string text;
                        if (!config.get(self.name(), text)) {
                            return Vector();
                        }
                        return parseOrThrow<P, Vector>(self, text);
                    },
                    py::arg("config"),
                    callDoc);
}

template<class P>
typename P::Value identity(P const&, typename P::Value const& value) {
    return value;
}

}  // namespace

void bindParameters(py::module_& m) {
    py::class_<Core::Choice>(m, "Choice")
            .def("num_choices", &Core::Choice::nChoices)
            .def("identifiers", [](const Core::Choice& self) {
                std::vector<std::string> identifiers;
                self.getIdentifiers(identifiers);
                return identifiers;
            })
            .def("values", [](const Core::Choice& self) {
                std::vector<Core::Choice::Value> values;
                self.getValues(values);
                return values;
            })
            .def("value", [](const Core::Choice& self, const std::string& identifier) {
                        // Choice::operator[] returns IllegalValue for an unknown identifier
                        Core::Choice::Value value = self[identifier];
                        if (value == Core::Choice::IllegalValue) {
                            throw py::value_error("invalid identifier \"" + identifier + "\" for this choice");
                        }
                        return value; }, py::arg("identifier"), "The value of `identifier`. Raises ValueError if it is not an identifier of this choice.")
            .def("identifier", [](const Core::Choice& self, Core::Choice::Value value) {
                        // Choice::operator[] returns an empty identifier for an unknown value
                        const std::string& identifier = self[value];
                        if (identifier == Core::Choice::IllegalIdentifier) {
                            throw py::value_error("invalid value " + std::to_string(value) + " for this choice");
                        }
                        return identifier; }, py::arg("value"), "The identifier of `value`. Raises ValueError if it is not a value of this choice.");

    bindScalarParameter<Core::ParameterBool>(m, "ParameterBool", identity<Core::ParameterBool>);
    bindScalarParameter<Core::ParameterInt>(m, "ParameterInt", identity<Core::ParameterInt>);
    bindScalarParameter<Core::ParameterString>(m, "ParameterString", identity<Core::ParameterString>);
    bindVectorParameter<Core::ParameterStringVector>(m, "ParameterStringVector");

    // A choice parameter's value is an index into its Choice; Python gets the identifier.
    bindScalarParameter<Core::ParameterChoice>(
            m, "ParameterChoice",
            [](Core::ParameterChoice const& self, Core::ParameterChoice::Value const& value) {
                return std::string(self.choice()[value]);
            })
            .def("choice", &Core::ParameterChoice::choice, py::return_value_policy::reference_internal);
}
