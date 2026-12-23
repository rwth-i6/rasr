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

#include "LabelScorer.hh"

#include <string>
#include <type_traits>

#include <pybind11/gil.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "Nn/LabelScorer/ScoreAccessor.hh"
#include "ScoringContext.hh"

namespace py = pybind11;

namespace Python {

namespace {

/*
 * Calls the python method `name` and returns its result as T, `Unimplemented` if the method is not overridden.
 * Python exceptions and pybind11 cast errors are turned into an error with code `Unknown`.
 */
template<typename T, typename... Args>
Core::Expected<T> callOverride(Nn::LabelScorer const* self, char const* name, Args const&... args) {
    py::gil_scoped_acquire gil;
    py::function           method = py::get_override(self, name);
    if (not method) {
        return std::unexpected(Core::Status(Core::StatusCode::Unimplemented, std::string("Python label scorer does not implement `") + name + "`"));
    }
    try {
        if constexpr (std::is_void_v<T>) {
            method(args...);
            return {};
        }
        else {
            return method(args...).template cast<T>();
        }
    }
    catch (py::error_already_set& exception) {
        if (not exception.matches(PyExc_Exception)) {
            throw;  // KeyboardInterrupt, SystemExit: not errors of the label scorer
        }
        return std::unexpected(Core::Status(Core::StatusCode::Unknown, std::string("Python label scorer error in `") + name + "`: " + exception.what()));
    }
    catch (std::exception const& exception) {  // pybind11 cast errors
        return std::unexpected(Core::Status(Core::StatusCode::Unknown, std::string("Python label scorer error in `") + name + "`: " + exception.what()));
    }
}

}  // namespace

PythonLabelScorer::PythonLabelScorer(Core::Configuration const& config)
        : Core::Component(config),
          Precursor(config) {
}

Core::Status PythonLabelScorer::signalNoMoreFeatures() {
    TRY(callOverride<void>(this, "signal_no_more_features"));
    return {};
}

Core::Expected<Nn::ScoringContextRef> PythonLabelScorer::getInitialScoringContext() {
    py::gil_scoped_acquire gil;
    py::object             pythonContext = TRY(getInitialPythonScoringContext());
    // Store `py::object` from virtual python call in a `PythonScoringContext`
    return Core::ref(new PythonScoringContext(std::move(pythonContext)));
}

Core::Expected<py::object> PythonLabelScorer::getInitialPythonScoringContext() {
    return callOverride<py::object>(this, "get_initial_scoring_context");
}

Core::Status PythonLabelScorer::addInput(Nn::DataView const& input) {
    // Call batched version
    return addInputs(input, 1);
}

Core::Status PythonLabelScorer::addInputs(Nn::DataView const& input, size_t nTimesteps) {
    Nn::DataView hostInput = TRY(input.toHost());

    py::gil_scoped_acquire gil;

    // Convert `input` to a `py::array` for virtual python call
    ssize_t featureDimSize = input.size() / nTimesteps;

    py::array_t<f32> inputArray(
            {static_cast<ssize_t>(nTimesteps), featureDimSize},
            {sizeof(f32) * featureDimSize, sizeof(f32)},
            hostInput.data());

    return addPythonInputs(inputArray);
}

Core::Status PythonLabelScorer::addPythonInputs(py::array const& inputs) {
    TRY(callOverride<void>(this, "add_inputs", inputs));
    return {};
}

void PythonLabelScorer::setInstance(py::object const& instance) {
    py::gil_scoped_acquire gil;
    pyInstance_ = instance;

    py::object allowedTransitionTypes = getPythonAllowedTransitionTypes();
    for (py::handle transitionType : allowedTransitionTypes) {
        enabledTransitions_.enable(transitionType.cast<Nn::TransitionType>());
    }
}

py::object PythonLabelScorer::getPythonAllowedTransitionTypes() {
    PYBIND11_OVERRIDE_PURE_NAME(
            py::object,
            Nn::LabelScorer,
            "allowed_transition_types",
            getPythonAllowedTransitionTypes);
}

Core::Expected<Nn::ScoringContextRef> PythonLabelScorer::extendedScoringContext(Nn::ScoringContextRef scoringContext, Nn::LabelIndex nextToken, Nn::TransitionType transitionType) {
    auto*                  pythonScoringContext = dynamic_cast<PythonScoringContext const*>(scoringContext.get());
    py::gil_scoped_acquire gil;
    py::object             newPythonContext = TRY(extendedPythonScoringContext(pythonScoringContext->object, nextToken, transitionType));
    // Store `py::object` from virtual python call in a `PythonScoringContext`
    return Core::ref(new PythonScoringContext(std::move(newPythonContext)));
}

Core::Expected<py::object> PythonLabelScorer::extendedPythonScoringContext(py::object const& pythonContext, Nn::LabelIndex nextToken, Nn::TransitionType transitionType) {
    return callOverride<py::object>(this, "extended_scoring_context", pythonContext, nextToken, transitionType);
}

Core::Expected<PythonLabelScorer::PythonScoresWithTimes> PythonLabelScorer::getPythonScoresWithTimes(std::vector<py::object> const& pythonContexts) {
    return callOverride<PythonScoresWithTimes>(this, "compute_scores_with_times", pythonContexts);
}

void PythonLabelScorer::resetInternal() {
    PYBIND11_OVERRIDE_PURE_NAME(
            void,
            LabelScorer,
            "reset",
            resetInternal);
}

Core::Expected<std::optional<Nn::ScoreAccessorRef>> PythonLabelScorer::computeScoreAccessor(Nn::ScoringContextRef scoringContext) {
    auto scoreAccessors = TRY(computeScoreAccessors({scoringContext}));
    return scoreAccessors.front();
}

Core::Expected<std::vector<std::optional<Nn::ScoreAccessorRef>>> PythonLabelScorer::computeScoreAccessors(std::vector<Nn::ScoringContextRef> const& scoringContexts) {
    std::vector<py::object> pythonContexts;

    pythonContexts.reserve(scoringContexts.size());

    // Extract the underlying `py::object`s from ScoringContexts in `requests` to supply them to the virtual python call
    for (auto const& scoringContext : scoringContexts) {
        auto* pythonScoringContext = dynamic_cast<PythonScoringContext const*>(scoringContext.get());
        pythonContexts.push_back(pythonScoringContext->object);
    }

    py::gil_scoped_acquire gil;

    PythonScoresWithTimes pythonScoresWithTimes = TRY(getPythonScoresWithTimes(pythonContexts));

    std::vector<std::optional<Nn::ScoreAccessorRef>> scoreAccessors(scoringContexts.size());
    for (size_t contextIndex = 0ul; contextIndex < scoringContexts.size(); ++contextIndex) {
        if (not pythonScoresWithTimes[contextIndex]) {
            countUncomputedAccessors();
            continue;
        }
        auto scoreVec                = std::make_shared<std::vector<Nn::Score>>(std::move(pythonScoresWithTimes[contextIndex]->first));
        scoreAccessors[contextIndex] = Core::ref(new Nn::VectorScoreAccessor(scoreVec, pythonScoresWithTimes[contextIndex]->second));
    }

    return scoreAccessors;
}

}  // namespace Python
