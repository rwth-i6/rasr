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

#include <memory>
#include <string>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <Nn/LabelScorer/CombineLabelScorer.hh>
#include <Nn/LabelScorer/CtcPrefixLabelScorer.hh>
#include <Nn/LabelScorer/EncoderDecoderLabelScorer.hh>
#include <Nn/LabelScorer/ForcedSequenceLabelScorer.hh>
#include <Nn/LabelScorer/ScaledLabelScorer.hh>
#include <Nn/Module.hh>
#include <Python/LabelScorer.hh>

#include "Errors.hh"

// Make it so that a `py::object` can use `Core::Ref` as a holder type instead of the usual `std::unique_ptr`.
// See https://pybind11.readthedocs.io/en/stable/advanced/smart_ptrs.html#custom-smart-pointers for official documentation.
PYBIND11_DECLARE_HOLDER_TYPE(T, Core::Ref<T>, true);

void registerPythonLabelScorer(std::string const& name, py::object const& pyLabelScorerClass) {
    // The factory is destroyed with the static objects of RASR, which happens after the python interpreter has been
    // finalized, when the reference can only be leaked
    std::shared_ptr<py::object> callable(new py::object(pyLabelScorerClass), [](py::object* object) {
        if (not Py_IsInitialized()) {
            object->release();
        }
        delete object;
    });
    Nn::Module::instance().labelScorerFactory().registerLabelScorer(
            name.c_str(),
            [callable](Core::Configuration const& config, Nn::ModelCache& modelCache) {
                py::gil_scoped_acquire gil;
                // Call constructor of `pyLabelScorerClass`
                py::object inst = (*callable)(config);
                inst.cast<Python::PythonLabelScorer*>()->setInstance(inst);
                return inst.cast<Core::Ref<Nn::LabelScorer>>();
            });
}

// Return the sub-scorer that is wrapped by the given label scorer
// If the label scorer is a CombineLabelScorer, return the sub-scorer at the specified index
Nn::ScaledLabelScorer* getSubScorer(Nn::ScaledLabelScorer& labelScorer, size_t index = 0) {
    auto wrappedLabelScorer = labelScorer.labelScorer();

    auto* combineScorer = dynamic_cast<Nn::CombineLabelScorer*>(wrappedLabelScorer.get());
    if (combineScorer) {
        return combineScorer->getSubScorer(index).get();
    }

    auto* encoderDecoderScorer = dynamic_cast<Nn::EncoderDecoderLabelScorer*>(wrappedLabelScorer.get());
    if (encoderDecoderScorer) {
        require(index == 0);
        return encoderDecoderScorer->getDecoderLabelScorer().get();
    }

    auto* ctcPrefixScorer = dynamic_cast<Nn::CtcPrefixLabelScorer*>(wrappedLabelScorer.get());
    if (ctcPrefixScorer) {
        require(index == 0);
        return ctcPrefixScorer->getCtcLabelScorer().get();
    }

    throw py::value_error("Label scorer does not a have a sub-scorer");
}

void bindLabelScorer(py::module_& module) {
    module.def(
            "register_label_scorer_type",
            &registerPythonLabelScorer,
            py::arg("name"),
            py::arg("label_scorer_cls"),
            "Register a custom label scorer type in the internal label scorer factory of RASR.\n\n"
            "Args:\n"
            "    name: The name under which the label scorer type is registered. The same name must be used in the RASR config\n"
            "          in order to make RASR instantiate a label scorer of this type later.\n"
            "    label_scorer_cls: A class that inherits from `librasr.LabelScorer` and implements the abstract methods.");

    py::enum_<Nn::TransitionType>(module, "TransitionType")
            .value("LABEL_TO_LABEL", Nn::TransitionType::LABEL_TO_LABEL)
            .value("LABEL_LOOP", Nn::TransitionType::LABEL_LOOP)
            .value("LABEL_TO_BLANK", Nn::TransitionType::LABEL_TO_BLANK)
            .value("BLANK_TO_LABEL", Nn::TransitionType::BLANK_TO_LABEL)
            .value("BLANK_LOOP", Nn::TransitionType::BLANK_LOOP)
            .value("LABEL_TO_SILENCE", Nn::TransitionType::LABEL_TO_SILENCE)
            .value("SILENCE_TO_LABEL", Nn::TransitionType::SILENCE_TO_LABEL)
            .value("SILENCE_LOOP", Nn::TransitionType::SILENCE_LOOP)
            .value("INITIAL_LABEL", Nn::TransitionType::INITIAL_LABEL)
            .value("INITIAL_BLANK", Nn::TransitionType::INITIAL_BLANK)
            .value("INITIAL_SILENCE", Nn::TransitionType::INITIAL_SILENCE)
            .value("WORD_EXIT", Nn::TransitionType::WORD_EXIT)
            .value("NONWORD_EXIT", Nn::TransitionType::NONWORD_EXIT)
            .value("SILENCE_EXIT", Nn::TransitionType::SILENCE_EXIT)
            .value("BLANK_EXIT", Nn::TransitionType::BLANK_EXIT)
            .value("SENTENCE_END", Nn::TransitionType::SENTENCE_END)
            .value("LABEL_TO_NONWORD", Nn::TransitionType::LABEL_TO_NONWORD)
            .value("BLANK_TO_NONWORD", Nn::TransitionType::BLANK_TO_NONWORD)
            .value("SILENCE_TO_NONWORD", Nn::TransitionType::SILENCE_TO_NONWORD)
            .value("NONWORD_TO_LABEL", Nn::TransitionType::NONWORD_TO_LABEL)
            .value("NONWORD_TO_BLANK", Nn::TransitionType::NONWORD_TO_BLANK)
            .value("NONWORD_TO_SILENCE", Nn::TransitionType::NONWORD_TO_SILENCE)
            .value("NONWORD_TO_NONWORD", Nn::TransitionType::NONWORD_TO_NONWORD)
            .value("NONWORD_LOOP", Nn::TransitionType::NONWORD_LOOP)
            .value("INITIAL_NONWORD", Nn::TransitionType::INITIAL_NONWORD);

    // Specify `Python::LabelScorer` as trampoline class and `Core::Ref<Nn::LabelScorer>` as holder type
    py::class_<Nn::LabelScorer, Python::PythonLabelScorer, Core::Ref<Nn::LabelScorer>> pyLabelScorer(
            module,
            "LabelScorer",
            "Abstract base class for label scorers. A label scorer is responsible for initializing and updating a 'scoring context'\n"
            "and then computing scores for tokens given a scoring context. This scoring context can be an arbitrary (hashable)\n"
            "python object depending on the needs of the model.\n"
            "For example for a CTC model, the scoring context could just be the current timestep. For a transducer model with\n"
            "LSTM prediction network it could be the timestep together with an LSTM hidden state tensor.\n"
            "Label scorers implemented in python can be used in conjunction with native RASR label scorers such as\n"
            "`CombineLabelScorer`, `EncoderDecoderLabelScorer` + `OnnxEncoder`, etc.\n"
            "A label scorer instance can be used by RASR in order to perform procedures such as search or forced alignment.\n"
            "Concrete subclasses need to implement the following methods:\n"
            " - `reset`\n"
            " - `signal_no_more_features`\n"
            " - `get_initial_scoring_context`\n"
            " - `allowed_transition_types`\n"
            " - `extended_scoring_context`\n"
            " - `add_inputs`\n"
            " - `compute_scores_with_times`\n"
            "Errors are reported by raising an exception, which makes the search fail the current segment.");

    pyLabelScorer.def(
            py::init<Core::Configuration const&>(),
            py::arg("config"),
            "Construct a label scorer from a RASR config.");

    pyLabelScorer.def(
            "reset",
            &Nn::LabelScorer::reset,
            "Reset any internal buffers and flags related to the current segment in order to prepare the label scorer for a new segment.");

    pyLabelScorer.def(
            "signal_no_more_features",
            [](Nn::LabelScorer& self) { throwOnError(self.signalNoMoreFeatures()); },
            "Signal to the label scorer that all features for the current segment have been passed.");

    pyLabelScorer.def(
            "get_initial_scoring_context",
            [](Python::PythonLabelScorer& self) { return valueOrThrow(self.getInitialPythonScoringContext()); },
            "Create some arbitrary (hashable) python object which symbolizes the scoring context in the first search step.");

    pyLabelScorer.def(
            "allowed_transition_types",
            [](Python::PythonLabelScorer& self) { return self.getPythonAllowedTransitionTypes(); },
            "Return an iterable of `TransitionType` values that can be scored by this label scorer.");

    pyLabelScorer.def(
            "extended_scoring_context",
            [](Python::PythonLabelScorer& self,
               py::object const&          context,
               Nn::LabelIndex             nextToken,
               Nn::TransitionType         transitionType) { return valueOrThrow(self.extendedPythonScoringContext(context, nextToken, transitionType)); },
            py::arg("context"),
            py::arg("next_token"),
            py::arg("transition_type"),
            "Create a new extended scoring context given the previous context and next token.\n\n"
            "Args:\n"
            "    context: The previous scoring context. The type of the object is the same as the one returned by `get_initial_scoring_context`.\n"
            "    next_token: The most recent token that has been hypothesized and can now be integrated into the scoring context.\n"
            "    transition_type: The kind of transition that has just been performed.\n\n"
            "Returns:\n"
            "    The extended scoring context. The type of the context should be the same as the type of the input `context`.");

    pyLabelScorer.def(
            "add_inputs",
            [](
                    Python::PythonLabelScorer& self,
                    py::array const&           inputs) { throwOnError(self.addPythonInputs(inputs)); },
            py::arg("inputs"),
            "Feed an array of input features to the label scorer.\n\n"
            "Args:\n"
            "    inputs: A numpy array of shape [T, F] containing the input features for `T` time steps.");

    pyLabelScorer.def(
            "compute_scores_with_times",
            [](Python::PythonLabelScorer&     self,
               std::vector<py::object> const& contexts) { return valueOrThrow(self.getPythonScoresWithTimes(contexts)); },
            py::arg("contexts"),
            "Compute the scores and timestamps of tokens given the current scoring contexts. Timestamps need to be computed because\n"
            "each label scorer may implement custom logic about how much time is advanced depending on the situation\n"
            "(e.g. vertical vs. diagonal blank transitions in transducer).\n\n"
            "Args:\n"
            "    contexts: A list of length `B` containing current scoring contexts for all requests. The type is the same as the one returned by"
            "              `get_initial_scoring_context` and `extended_scoring_context`.\n"
            "Returns:\n"
            "    A vector of length `B` containing either `None` if the label scorer is not ready to process the requests\n"
            "    (e.g. expects more features or segment end signal) or a tuple of a score-list and a timestamp for each context. The returned\n"
            "    timestamps will be used to form word boundaries in the search traceback.");

    py::class_<Nn::ScaledLabelScorer, Nn::LabelScorer, Core::Ref<Nn::ScaledLabelScorer>> pyScaledLabelScorer(
            module,
            "ScaledLabelScorer",
            "Label scorer with configurable scale.");

    pyScaledLabelScorer.def(
            "label_scorer",
            &Nn::ScaledLabelScorer::labelScorer,
            "Return the label scorer that is scaled, e.g. to access functions of specific label scorer types.");

    pyScaledLabelScorer.def(
            "set_scale",
            &Nn::ScaledLabelScorer::setScale,
            py::arg("scale"),
            "Set the label scorer scale, overriding the value from the config.");

    pyScaledLabelScorer.def(
            "scale",
            &Nn::ScaledLabelScorer::scale,
            "Return the current label scorer scale.");

    pyScaledLabelScorer.def(
            "get_sub_scorer",
            &getSubScorer,
            py::arg("index") = 0ul,
            py::return_value_policy::reference_internal,
            "Return the wrapped sub-scorer.");

    py::class_<Nn::ForcedSequenceLabelScorer, Nn::LabelScorer, Core::Ref<Nn::ForcedSequenceLabelScorer>> pyForcedSequenceLabelScorer(
            module,
            "ForcedSequenceLabelScorer",
            "Label scorer that only allows a given label sequence (score 0 for its labels, `infinity-score` otherwise),\n"
            "for forced (re-)scoring of the sequence with the other label scorers of the search.");

    pyForcedSequenceLabelScorer.def(
            "set_target_sequence",
            &Nn::ForcedSequenceLabelScorer::setTargetSequence,
            py::arg("target_sequence"),
            "Set the label indices (without sentence end and nonwords) that the following segments are forced to.\n"
            "Call before passing the features of the segment, e.g. before `recognize_segment`; the sequence is kept until it is replaced.");

    pyForcedSequenceLabelScorer.def(
            "set_target_text",
            [](Nn::ForcedSequenceLabelScorer& self, std::string const& text) { throwOnError(self.setTargetText(text)); },
            py::arg("text"),
            "Like `set_target_sequence`, but tokenizes the text with the tokenizer of the label scorer's `tokenizer` sub-component.\n"
            "Raises a `RuntimeError` if no tokenizer is configured or the text can't be tokenized."),
}
