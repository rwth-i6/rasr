/** Copyright 2020 RWTH Aachen University. All rights reserved.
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
#include "Module.hh"

#include <Core/Application.hh>
#include <Core/FormatSet.hh>
#include <Flow/Registry.hh>
#include <Nn/DummyCompressedVectorFactory.hh>
#include <Nn/FixedQuantizationCompressedVectorFactory.hh>
#include <Nn/QuantizedCompressedVectorFactory.hh>
#include <Nn/ReducedPrecisionCompressedVectorFactory.hh>

#include "LabelScorer/CombineLabelScorer.hh"
#include "LabelScorer/CtcPrefixLabelScorer.hh"
#include "LabelScorer/EncoderDecoderLabelScorer.hh"
#include "LabelScorer/EncoderFactory.hh"
#include "LabelScorer/ForcedSequenceLabelScorer.hh"
#include "LabelScorer/NoOpLabelScorer.hh"
#include "LabelScorer/PrefixSpeechLmOnnxLabelScorer.hh"
#include "LabelScorer/PriorLabelScorer.hh"
#include "LabelScorer/TransitionLabelScorer.hh"
#include "Statistics.hh"

#ifdef MODULE_ONNX
#include <Onnx/OnnxLstmStateManager.hh>
#include <Onnx/OnnxTransformerStateManager.hh>
#ifdef MODULE_CUDA
#include <Onnx/LstmCudaStateManager.hh>
#include <Onnx/TransformerCudaStateManager.hh>
#endif

#include "LabelScorer/FixedContextOnnxLabelScorer.hh"
#include "LabelScorer/FullContextOnnxLabelScorer.hh"
#include "LabelScorer/NoContextOnnxLabelScorer.hh"
#include "LabelScorer/PrefixSpeechLmOnnxLabelScorer.hh"
#include "LabelScorer/StateManagedOnnxLabelScorer.hh"
#include "LabelScorer/StatefulOnnxLabelScorer.hh"
#include "LabelScorer/StatefulTransducerOnnxLabelScorer.hh"
#endif

#ifdef MODULE_NN
#include <Mm/FeatureScorerFactory.hh>
#include <Mm/Module.hh>
#ifdef MODULE_NN_SEQUENCE_TRAINING
#include "EmissionLatticeRescorer.hh"
#endif
#include "BatchFeatureScorer.hh"
#include "FeatureScorer.hh"
#include "NeuralNetworkForwardNode.hh"
#include "TrainerFeatureScorer.hh"
#endif
#ifdef MODULE_PYTHON
#include "PythonFeatureScorer.hh"
#endif

using namespace Nn;

namespace {

enum CompressedVectorFactoryType {
    DummyCompressedVectorFactoryType,
    FixedQuantizationCompressedVectorFactoryType,
    QuantizedCompressedVectorFactoryType,
    ReducedPrecisionCompressedVectorFactoryType
};

#ifdef MODULE_ONNX
enum StateManagerType {
    LstmStateManagerType,  // CPU or CUDA, depending on the execution provider of the session
    LstmCpuStateManagerType,
    LstmCudaStateManagerType,
    TransformerStateManagerType,  // CPU or CUDA, depending on the execution provider of the session
    TransformerCpuStateManagerType,
    TransformerCudaStateManagerType,
    TransformerStateManager16BitType,
    TransformerStateManager8BitType,
};
#endif

// Function to create further encoders with the same configuration, e.g. one encoder per segment.
// The model cache is copied so that all these encoders share the models that are already loaded.
EncoderDecoderLabelScorer::EncoderCreationFunction encoderCreationFunction(EncoderFactory const& encoderFactory, Core::Configuration const& config, ModelCache const& modelCache) {
    auto sharedModelCache = std::make_shared<ModelCache>(modelCache);
    return [&encoderFactory, config, sharedModelCache]() {
        return encoderFactory.createEncoder(config, *sharedModelCache);
    };
}

}  // namespace

const Core::Choice Module_::compressedVectorFactoryTypeChoice(
        "dummy", DummyCompressedVectorFactoryType,
        "fixed-quantization", FixedQuantizationCompressedVectorFactoryType,
        "quantized", QuantizedCompressedVectorFactoryType,
        "reduced-precision", ReducedPrecisionCompressedVectorFactoryType,
        Core::Choice::endMark());

const Core::ParameterChoice Module_::compressedVectorFactoryTypeParam(
        "type",
        &Module_::compressedVectorFactoryTypeChoice,
        "type of compressed vector factory",
        DummyCompressedVectorFactoryType);

#ifdef MODULE_ONNX
const Core::Choice Module_::stateManagerTypeChoice(
        "lstm", LstmStateManagerType,
        "lstm-cpu", LstmCpuStateManagerType,
        "lstm-cuda", LstmCudaStateManagerType,
        "transformer", TransformerStateManagerType,
        "transformer-cpu", TransformerCpuStateManagerType,
        "transformer-cuda", TransformerCudaStateManagerType,
        "transformer-16bit", TransformerStateManager16BitType,
        "transformer-8bit", TransformerStateManager8BitType,
        Core::Choice::endMark());

const Core::ParameterChoice Module_::stateManagerTypeParam(
        "type",
        &Module_::stateManagerTypeChoice,
        "type of the state manager",
        LstmStateManagerType);
#endif

Module_::Module_()
        : formats_(nullptr),
          encoderFactory_(),
          labelScorerFactory_() {
    Flow::Registry::Instance& registry = Flow::Registry::instance();

#ifdef MODULE_NN
    /* neural network forward node */
    registry.registerFilter<NeuralNetworkForwardNode>();

    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<OnDemandFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnOnDemanHybrid, "nn-on-demand-hybrid");
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<FullFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnFullHybrid, "nn-full-hybrid");
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<PrecomputedFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnPrecomputedHybrid, "nn-precomputed-hybrid");
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<BatchFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnBatchFeatureScorer, "nn-batch-feature-scorer");
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<TrainerFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnTrainerFeatureScorer, "nn-trainer-feature-scorer");
#endif
#ifdef MODULE_NN_SEQUENCE_TRAINING
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<CachedNeuralNetworkFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            nnCached, "nn-cached");

#endif
#ifdef MODULE_PYTHON
    Mm::Module::instance().featureScorerFactory()->registerFeatureScorer<PythonFeatureScorer, Mm::MixtureSet, Mm::AbstractMixtureSetLoader>(
            pythonFeatureScorer, "python-feature-scorer");
#endif

    // Performs log-linear combination of multiple sub-label-scorers
    labelScorerFactory_.registerLabelScorer(
            "combine",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new CombineLabelScorer(config, modelCache));
            });

    // A label scorer that wraps a time-synchronous CTC scorer and computes label-synchronous prefix scores
    labelScorerFactory_.registerLabelScorer(
            "ctc-prefix",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new CtcPrefixLabelScorer(config, modelCache));
            });

    // Assumes inputs are already finished scores and just passes on the score at the current step
    labelScorerFactory_.registerLabelScorer(
            "no-op",
            [](Core::Configuration const& config, ModelCache&) {
                return Core::ref(new StepwiseNoOpLabelScorer(config));
            });

    // Same as no-op, but can also negate output and subtract prior
    labelScorerFactory_.registerLabelScorer(
            "prior",
            [](Core::Configuration const& config, ModelCache&) {
                return Core::ref(new PriorLabelScorer(config));
            });

    // Only allows a given label sequence (score 0 for its labels, infinity otherwise), for forced scoring of the sequence
    labelScorerFactory_.registerLabelScorer(
            "forced-sequence",
            [](Core::Configuration const& config, ModelCache&) {
                return Core::ref(new ForcedSequenceLabelScorer(config));
            });

    // A label scorer consisting of an encoder that pre-processes the features and another label scorer acting as decoder
    labelScorerFactory_.registerLabelScorer(
            "encoder-decoder",
            [this](Core::Configuration const& config, ModelCache& modelCache) {
                Core::Configuration encoderConfig(config, "encoder");
                auto                encoder = encoderFactory_.createEncoder(encoderConfig, modelCache);
                auto                decoder = labelScorerFactory_.createLabelScorer(Core::Configuration(config, "decoder"), modelCache);
                return Core::ref(new EncoderDecoderLabelScorer(config, encoder, decoder, encoderCreationFunction(encoderFactory_, encoderConfig, modelCache)));
            });

    // A label scorer consisting of an encoder that produces scores based on the features
    labelScorerFactory_.registerLabelScorer(
            "encoder-only",
            [this](Core::Configuration const& config, ModelCache& modelCache) {
                Core::Ref<LabelScorer> decoder = Core::ref(new StepwiseNoOpLabelScorer(config));

                Core::Ref<ScaledLabelScorer> scaledDecoder = Core::ref(new ScaledLabelScorer(Core::Configuration(config, "decoder"), decoder));

                Core::Configuration encoderConfig(config, "encoder");
                auto                encoder = encoderFactory_.createEncoder(encoderConfig, modelCache);
                return Core::ref(new EncoderDecoderLabelScorer(config, encoder, scaledDecoder, encoderCreationFunction(encoderFactory_, encoderConfig, modelCache)));
            });

#ifdef MODULE_ONNX
    // Compute scores by forwarding a single input feature vector without history through an ONNX model
    labelScorerFactory_.registerLabelScorer(
            "no-context-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new NoContextOnnxLabelScorer(config, modelCache));
            });

    // Compute scores by forwarding a single input feature vector together with a fixed-size history through an ONNX model
    labelScorerFactory_.registerLabelScorer(
            "fixed-context-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new FixedContextOnnxLabelScorer(config, modelCache));
            });

    // Compute scores by forwarding a single input feature vector together with the full history through an ONNX model
    labelScorerFactory_.registerLabelScorer(
            "full-context-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new FullContextOnnxLabelScorer(config, modelCache));
            });

    // Feed speech-conditioned prompt into LM as prefix before decoding. Uses StateManager.
    labelScorerFactory_.registerLabelScorer(
            "prefix-speech-lm-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new PrefixSpeechLmOnnxLabelScorer(config, modelCache));
            });

    // Compute scores based on hidden state tensors.
    labelScorerFactory_.registerLabelScorer(
            "stateful-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new StatefulOnnxLabelScorer(config, modelCache));
            });

    // Compute scores based on input-feature and hidden-state where the hidden-state only depends on the token history
    labelScorerFactory_.registerLabelScorer(
            "stateful-transducer-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new StatefulTransducerOnnxLabelScorer(config, modelCache));
            });

    // Compute scores with recurrent ONNX state packing delegated to a StateManager.
    labelScorerFactory_.registerLabelScorer(
            "state-managed-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new StateManagedOnnxLabelScorer(config, modelCache));
            });
#endif

    // Compute scores with recurrent ONNX state packing delegated to a StateManager.
    labelScorerFactory_.registerLabelScorer(
            "state-managed-onnx",
            [](Core::Configuration const& config, ModelCache& modelCache) {
                return Core::ref(new StateManagedOnnxLabelScorer(config, modelCache));
            });

    // Returns predefined scores based on the transition type of each score request
    labelScorerFactory_.registerLabelScorer(
            "transition",
            [](Core::Configuration const& config, ModelCache&) {
                return Core::ref(new TransitionLabelScorer(config));
            });
};

Module_::~Module_() {
    if (formats_)
        delete formats_;
}

Core::FormatSet& Module_::formats() {
    Core::Configuration c = Core::Configuration(Core::Application::us()->getConfiguration(), "file-format-set");
    if (!formats_) {
        formats_ = new Core::FormatSet(c);
        formats_->registerFormat("bin", new Core::CompressedBinaryFormat<Statistics<f32>>(), true);
        formats_->registerFormat("bin", new Core::CompressedBinaryFormat<Statistics<f64>>(), true);
    }
    return *formats_;
}

EncoderFactory& Module_::encoderFactory() {
    return encoderFactory_;
}

LabelScorerFactory& Module_::labelScorerFactory() {
    return labelScorerFactory_;
}

CompressedVectorFactoryPtr<float> Module_::createCompressedVectorFactory(Core::Configuration const& config) {
    switch (compressedVectorFactoryTypeParam(config)) {
        case DummyCompressedVectorFactoryType:
            return CompressedVectorFactoryPtr<float>(new DummyCompressedVectorFactory<float>(config));
        case FixedQuantizationCompressedVectorFactoryType:
            return CompressedVectorFactoryPtr<float>(new FixedQuantizationCompressedVectorFactory(config));
        case QuantizedCompressedVectorFactoryType:
            return CompressedVectorFactoryPtr<float>(new QuantizedCompressedVectorFactory(config));
        case ReducedPrecisionCompressedVectorFactoryType:
            return CompressedVectorFactoryPtr<float>(new ReducedPrecisionCompressedVectorFactory(config));
        default:
            defect();
    }
}

#ifdef MODULE_ONNX
std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>> Module_::createStateManager(Core::Configuration const&  config,
                                                                                                        Onnx::ExecutionProviderType sessionExecutionProvider) {
    auto type = stateManagerTypeParam(config);
    if (type == LstmStateManagerType or type == TransformerStateManagerType) {
        // States on the device if the session runs on CUDA (and RASR supports device memory), otherwise on the host.
        // The quantized variants (-16bit, -8bit) have no device version and are not switched.
#ifdef MODULE_CUDA
        bool onDevice = sessionExecutionProvider == Onnx::ExecutionProviderType::cuda;
#else
        bool onDevice = false;
#endif
        bool isLstm = type == LstmStateManagerType;
        if (isLstm) {
            type = onDevice ? LstmCudaStateManagerType : LstmCpuStateManagerType;
        }
        else {
            type = onDevice ? TransformerCudaStateManagerType : TransformerCpuStateManagerType;
        }
        Core::Application::us()->log("State manager %s: using %s%s for a session on the %s execution provider",
                                     config.getSelection().c_str(),
                                     isLstm ? "lstm" : "transformer",
                                     onDevice ? "-cuda" : "-cpu",
                                     sessionExecutionProvider == Onnx::ExecutionProviderType::cuda ? "CUDA" : "CPU");
    }
    switch (type) {
        case LstmCpuStateManagerType:
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::OnnxLstmStateManager(config));
        case LstmCudaStateManagerType:
#ifdef MODULE_CUDA
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::LstmCudaStateManager(config));
#else
            Core::Application::us()->criticalError("State manager type lstm-cuda requires RASR compiled with MODULE_CUDA");
            return nullptr;
#endif
        case TransformerCpuStateManagerType:
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::OnnxTransformerStateManager<float>(config));
        case TransformerStateManager16BitType:
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::OnnxTransformerStateManager<int16_t>(config));
        case TransformerStateManager8BitType:
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::OnnxTransformerStateManager<int8_t>(config));
        case TransformerCudaStateManagerType:
#ifdef MODULE_CUDA
            return std::unique_ptr<AbstractStateManager<Onnx::Value, Onnx::OnnxStateVariable>>(
                    new Onnx::TransformerCudaStateManager(config));
#else
            Core::Application::us()->criticalError("State manager type transformer-cuda requires RASR compiled with MODULE_CUDA");
            return nullptr;
#endif
        default:
            defect();
    }
}
#endif
