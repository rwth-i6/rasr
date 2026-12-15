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

#include <algorithm>

#include <Flf/Map.hh>
#include <Flf/Module.hh>
#include <Flf/NBest.hh>
#include <Flf/RecognizerV2.hh>
#include <Nn/LabelScorer/CombineLabelScorer.hh>
#include <Nn/LabelScorer/EncoderDecoderLabelScorer.hh>
#include <Nn/LabelScorer/ForcedSequenceLabelScorer.hh>
#include <Nn/LabelScorer/ScaledLabelScorer.hh>
#include <Search/Module.hh>
#include <Speech/ModelCombination.hh>
#ifdef MODULE_ONNX
#include <Nn/LabelScorer/PrefixSpeechLmOnnxLabelScorer.hh>
#endif


namespace py = pybind11;

namespace {

// Convert a search traceback to a python traceback. If `afterCut` is set, the first trace is the trace where the history was
// cut, so it is skipped.
Traceback searchTracebackToPythonTraceback(Core::Ref<Search::Traceback const> traceback, bool afterCut) {
    std::vector<TracebackItem> result;
    result.reserve(traceback->size());

    auto begin    = traceback->begin();
    u32  prevTime = 0;
    if (afterCut and begin != traceback->end()) {
        // After a cut, tracebacks start at the cut trace, whose word was already returned by `getCommonPrefix`
        prevTime = begin->time;
        ++begin;
    }

    for (auto it = begin; it != traceback->end(); ++it) {
        if (not it->pronunciation or not it->pronunciation->lemma()) {
            continue;
        }
        result.push_back({
                .lemma     = it->pronunciation->lemma()->symbol(),
                .amScore   = it->score.acoustic,
                .lmScore   = it->score.lm,
                .startTime = prevTime,
                .endTime   = it->time,
        });
        prevTime = it->time;
    }
    return result;
}

// Convert the search lattice to a n-best list of python tracebacks
std::vector<Traceback> searchLatticeToNBestList(Core::Ref<Search::LatticeAdaptor const> lattice,
                                                Flf::LexiconRef                         lexicon,
                                                Flf::LatticeHandler*                    latticeHandler,
                                                Speech::ModelCombination const&         modelCombination,
                                                size_t                                  nBestSize) {
    // Searches without LM (e.g. the lexicon-free ones) have no scale to undo
    auto const lmScale = modelCombination.languageModel() ? modelCombination.languageModel()->scale() : 1.0;

    // Use Flf functions to convert search lattice to n-best lattice
    auto flfLattice   = convertSearchLatticeToFlf(lexicon, lattice, latticeHandler, "", lmScale);
    auto mapLattice   = Flf::mapInput(flfLattice, Flf::MapToLemma);
    auto nBestLattice = Flf::nbest(mapLattice, nBestSize, true);

    Fsa::ConstAlphabetRef alphabet   = nBestLattice->getInputAlphabet();
    auto                  semiring   = nBestLattice->semiring();
    auto                  boundaries = nBestLattice->getBoundaries();

    auto amId = semiring->id("am");
    auto lmId = semiring->id("lm");

    // The Flf lattice divides the LM part of the search lattice by the scale in its semiring. Multiply it back in to
    // report the LM scores scaled, exactly as `getCurrentBestTraceback` does.
    auto const flfLmScale = flfLattice->semiring()->scale(flfLattice->semiring()->id("lm"));

    std::vector<Traceback> result;

    auto initialState = nBestLattice->getState(nBestLattice->initialStateId());

    // The nbest lattice looks roughly like this where each outgoing arc from the initial state goes into
    // a linear path which can be followed until the end:
    //  /-----\
    // o ------o
    //  \-----/
    for (auto arcIter = initialState->begin(); arcIter != initialState->end(); ++arcIter) {
        Traceback  tb;
        u32        prevTime = 0;
        Flf::Score amScore  = 0;
        Flf::Score lmScore  = 0;

        auto arc = arcIter;

        while (true) {
            auto nextState = nBestLattice->getState(arc->target());
            auto endTime   = boundaries->time(nextState->id());

            if (arc->input() != Fsa::Epsilon) {
                auto label = alphabet->symbol(arc->input());

                amScore += arc->score(amId);
                lmScore += arc->score(lmId) * flfLmScale;

                tb.push_back({.lemma     = label,
                              .amScore   = amScore,
                              .lmScore   = lmScore,
                              .startTime = prevTime,
                              .endTime   = endTime});
            }

            prevTime = endTime;

            if (nextState->hasArcs()) {
                arc = nextState->begin();
            }
            else {
                break;
            }
        }

        result.push_back(tb);
    }

    return result;
}

// Wrap a feature array of shape [F] or [1, F] into a DataView
Nn::DataView featureToDataView(Core::Component const& component, py::array_t<f32> const& feature) {
    size_t F = 0ul;
    if (feature.ndim() == 2) {
        if (feature.shape(0) != 1) {
            component.error() << "Received feature tensor with non-trivial batch dimension " << feature.shape(0) << "; should be 1";
        }
        F = feature.shape(1);
    }
    else if (feature.ndim() == 1) {
        F = feature.shape(0);
    }
    else {
        component.error() << "Received feature vector of invalid dim " << feature.ndim() << "; should be 1 or 2";
    }

    return {feature, F};
}

// Wrap an array of features of shape [T, F] or [1, T, F] into a DataView; returns it together with the number of timesteps T
std::pair<Nn::DataView, size_t> featuresToDataView(Core::Component const& component, py::array_t<f32> const& features) {
    size_t T = 0ul;
    size_t F = 0ul;
    if (features.ndim() == 3) {
        if (features.shape(0) != 1) {
            component.error() << "Received feature tensor with non-trivial batch dimension " << features.shape(0) << "; should be 1";
        }
        T = features.shape(1);
        F = features.shape(2);
    }
    else if (features.ndim() == 2) {
        T = features.shape(0);
        F = features.shape(1);
    }
    else {
        component.error() << "Received feature tensor of invalid dim " << features.ndim() << "; should be 2 or 3";
    }

    return {Nn::DataView(features, T * F), T};
}

#ifdef MODULE_ONNX
// Collect all prefix speech LM label scorers, also inside scaled, combine and encoder-decoder label scorers
void findPrefixSpeechLms(Nn::LabelScorer* labelScorer, std::vector<Nn::PrefixSpeechLmOnnxLabelScorer*>& result) {
    if (auto* prefixSpeechLm = dynamic_cast<Nn::PrefixSpeechLmOnnxLabelScorer*>(labelScorer)) {
        result.push_back(prefixSpeechLm);
    }
    else if (auto* scaled = dynamic_cast<Nn::ScaledLabelScorer*>(labelScorer)) {
        findPrefixSpeechLms(scaled->labelScorer().get(), result);
    }
    else if (auto* combine = dynamic_cast<Nn::CombineLabelScorer*>(labelScorer)) {
        for (size_t i = 0ul; i < combine->numSubScorers(); ++i) {
            findPrefixSpeechLms(combine->getSubScorer(i).get(), result);
        }
    }
    else if (auto* encoderDecoder = dynamic_cast<Nn::EncoderDecoderLabelScorer*>(labelScorer)) {
        findPrefixSpeechLms(encoderDecoder->getDecoderLabelScorer().get(), result);
    }
}
#endif

typedef std::map<std::string, std::vector<s32>> GroupPrompts;  // prompt group (`prompt-group`) -> prompt

// Override the prompts of all prefix speech LM label scorers of the model combination for the segment, if prompts are given.
// Label scorers of a named prompt group get the prompts given for their group, if any, instead of the default ones.
void setPrompts(Core::Component const&                 component,
                Speech::ModelCombination const&        modelCombination,
                std::optional<std::vector<s32>> const& initialPrompt,
                std::optional<std::vector<s32>> const& suffixPrompt,
                Nn::SegmentId                          segment,
                GroupPrompts const&                    groupInitialPrompts = {},
                GroupPrompts const&                    groupSuffixPrompts  = {}) {
    if (not initialPrompt and not suffixPrompt and groupInitialPrompts.empty() and groupSuffixPrompts.empty()) {
        return;
    }

    bool found = false;
#ifdef MODULE_ONNX
    std::vector<Nn::PrefixSpeechLmOnnxLabelScorer*> prefixSpeechLms;
    for (auto const& labelScorer : modelCombination.labelScorers()) {
        findPrefixSpeechLms(labelScorer.get(), prefixSpeechLms);
    }
    for (auto const* groupPrompts : {&groupInitialPrompts, &groupSuffixPrompts}) {
        for (auto const& [group, prompt] : *groupPrompts) {
            if (std::none_of(prefixSpeechLms.begin(), prefixSpeechLms.end(), [&group](auto* lm) { return lm->promptGroup() == group; })) {
                component.error() << "Prompts were given for the prompt group \"" << group << "\" but no prefix-speech-lm-onnx label scorer has this prompt-group";
            }
        }
    }
    for (auto* prefixSpeechLm : prefixSpeechLms) {
        auto groupInitial = groupInitialPrompts.find(prefixSpeechLm->promptGroup());
        auto groupSuffix  = groupSuffixPrompts.find(prefixSpeechLm->promptGroup());
        if (groupInitial != groupInitialPrompts.end()) {
            prefixSpeechLm->setInitialPrompt(groupInitial->second, segment);
        }
        else if (initialPrompt) {
            prefixSpeechLm->setInitialPrompt(*initialPrompt, segment);
        }
        if (groupSuffix != groupSuffixPrompts.end()) {
            prefixSpeechLm->setSuffixPrompt(groupSuffix->second, segment);
        }
        else if (suffixPrompt) {
            prefixSpeechLm->setSuffixPrompt(*suffixPrompt, segment);
        }
    }
    found = not prefixSpeechLms.empty();
#endif
    if (not found) {
        component.error() << "Prompts were given but there is no prefix-speech-lm-onnx label scorer";
    }
}

// Set the activation steering vectors ([K, F]) of the prefix speech LM label scorers of the default prompt group for the
// segment, if given
void setSteeringVectors(Core::Component const&                                 component,
                 Speech::ModelCombination const&                                modelCombination,
                 std::optional<SearchAlgorithm::SteeringVectors> const&         steering,
                 Nn::SegmentId                                                  segment) {
    if (not steering) {
        return;
    }
    if (steering->ndim() != 2) {
        component.error() << "Received steering vectors of invalid dim " << steering->ndim() << "; should be 2 ([K, F])";
        return;
    }
    bool found = false;
#ifdef MODULE_ONNX
    std::vector<Nn::PrefixSpeechLmOnnxLabelScorer*> prefixSpeechLms;
    for (auto const& labelScorer : modelCombination.labelScorers()) {
        findPrefixSpeechLms(labelScorer.get(), prefixSpeechLms);
    }
    std::vector<f32> vectors(steering->data(), steering->data() + steering->size());
    for (auto* prefixSpeechLm : prefixSpeechLms) {
        if (not prefixSpeechLm->promptGroup().empty()) {
            continue;  // Only the default prompt group is steered
        }
        if (static_cast<size_t>(steering->shape(0)) != prefixSpeechLm->numSteeringLayers() or static_cast<size_t>(steering->shape(1)) != prefixSpeechLm->steeringDim()) {
            component.error() << "Received steering vectors of shape [" << steering->shape(0) << ", " << steering->shape(1) << "]; the step model expects ["
                              << prefixSpeechLm->numSteeringLayers() << ", " << prefixSpeechLm->steeringDim() << "]";
            return;
        }
        prefixSpeechLm->setSteering(vectors, segment);
        found = true;
    }
#endif
    if (not found) {
        component.error() << "Steering vectors were given but there is no prefix-speech-lm-onnx label scorer of the default prompt group";
    }
}

// Collect all forced-sequence label scorers, also inside scaled, combine and encoder-decoder label scorers
void findForcedSequenceScorers(Nn::LabelScorer* labelScorer, std::vector<Nn::ForcedSequenceLabelScorer*>& result) {
    if (auto* forcedSequence = dynamic_cast<Nn::ForcedSequenceLabelScorer*>(labelScorer)) {
        result.push_back(forcedSequence);
    }
    else if (auto* scaled = dynamic_cast<Nn::ScaledLabelScorer*>(labelScorer)) {
        findForcedSequenceScorers(scaled->labelScorer().get(), result);
    }
    else if (auto* combine = dynamic_cast<Nn::CombineLabelScorer*>(labelScorer)) {
        for (size_t i = 0ul; i < combine->numSubScorers(); ++i) {
            findForcedSequenceScorers(combine->getSubScorer(i).get(), result);
        }
    }
    else if (auto* encoderDecoder = dynamic_cast<Nn::EncoderDecoderLabelScorer*>(labelScorer)) {
        findForcedSequenceScorers(encoderDecoder->getDecoderLabelScorer().get(), result);
    }
}

// Set the target sequence of all forced-sequence label scorers of the model combination for the segment, if given
void setTargetSequence(Core::Component const&                 component,
                       Speech::ModelCombination const&        modelCombination,
                       std::optional<std::vector<s32>> const& targetSequence,
                       Nn::SegmentId                          segment) {
    if (not targetSequence) {
        return;
    }

    std::vector<Nn::ForcedSequenceLabelScorer*> forcedSequenceScorers;
    for (auto const& labelScorer : modelCombination.labelScorers()) {
        findForcedSequenceScorers(labelScorer.get(), forcedSequenceScorers);
    }
    if (forcedSequenceScorers.empty()) {
        component.error() << "A target sequence was given but there is no forced-sequence label scorer";
        return;
    }
    std::vector<Nn::LabelIndex> labels(targetSequence->begin(), targetSequence->end());
    for (auto* forcedSequenceScorer : forcedSequenceScorers) {
        forcedSequenceScorer->setTargetSequence(labels, segment);
    }
}

// The prompt of each group for the segment with the given input index
GroupPrompts promptsOfSegment(std::map<std::string, std::vector<std::vector<s32>>> const& groupPrompts, size_t index) {
    GroupPrompts result;
    for (auto const& [group, prompts] : groupPrompts) {
        result.emplace(group, prompts[index]);
    }
    return result;
}

}  // namespace

SearchAlgorithm::SearchAlgorithm(const Core::Configuration& c)
        : Core::Component(c),
          latticeHandler_(Flf::Module::instance().createLatticeHandler(config)),
          searchAlgorithm_(Search::Module::instance().createSearchAlgorithmV2(select("search-algorithm"))),
          lexicon_(new Flf::Lexicon(select("lexicon"))),
          modelCombination_(config, searchAlgorithm_->requiredModelCombination(), searchAlgorithm_->requiredAcousticModel(), lexicon_) {
    latticeHandler_->setLexicon(lexicon_);
    searchAlgorithm_->setModelCombination(modelCombination_);
}

SearchAlgorithm::~SearchAlgorithm() {
    closeSegmentLog();
}

template<typename F>
auto SearchAlgorithm::interruptible(F&& f) -> decltype(f()) {
    try {
        return f();
    }
    catch (py::error_already_set&) {
        status_ = Core::Status(Core::StatusCode::Cancelled, "Segment interrupted by a python exception, start a new one with enter_segment");
        closeSegmentLog();
        throw;
    }
}

Speech::ModelCombination& SearchAlgorithm::modelCombination() {
    return modelCombination_;
}

Core::Status SearchAlgorithm::enterSegment(std::string const& name) {
    if (segmentOpen_) {
        warning() << "enter_segment was called while segment " << segmentIndex_ << " is still open; closing it implicitly";
        closeSegmentLog();
    }

    auto open = Core::XmlOpen("segment") + Core::XmlAttribute("index", segmentIndex_);
    if (not name.empty()) {
        open += Core::XmlAttribute("name", name);
    }
    clog() << open;
    segmentOpen_ = true;

    lastCommonPrefix_.reset();
    cutTrace_.reset();

    status_ = interruptible([&] { return searchAlgorithm_->enterSegment(); });
    return status_;
}

Core::Status SearchAlgorithm::finishSegment() {
    if (not status_.ok()) {
        // The segment already failed, so don't run the search on it again
        closeSegmentLog();
        return status_;
    }

    // Run the search first so that its statistics are logged inside the segment element
    status_ = interruptible([&] { return searchAlgorithm_->finishSegment(); });

    if (not segmentOpen_) {
        warning() << "finish_segment was called without a matching enter_segment";
        return status_;
    }
    closeSegmentLog();
    return status_;
}

Core::Status SearchAlgorithm::putFeature(py::array_t<f32> const& feature) {
    if (not status_.ok()) {
        return status_;
    }

    size_t F = 0ul;
    if (feature.ndim() == 2) {
        if (feature.shape(0) != 1) {
            error() << "Received feature tensor with non-trivial batch dimension " << feature.shape(0) << "; should be 1";
        }
        F = feature.shape(1);
    }
    else if (feature.ndim() == 1) {
        F = feature.shape(0);
    }
    else {
        error() << "Received feature vector of invalid dim " << feature.ndim() << "; should be 1 or 2";
    }

    status_ = interruptible([&] { return searchAlgorithm_->putFeature({feature, F}); });
    return status_;
}

Core::Status SearchAlgorithm::putFeatures(py::array_t<f32> const& features) {
    if (not status_.ok()) {
        return status_;
    }

    size_t T = 0ul;
    size_t F = 0ul;
    if (features.ndim() == 3) {
        if (features.shape(0) != 1) {
            error() << "Received feature tensor with non-trivial batch dimension " << features.shape(0) << "; should be 1";
        }
        T = features.shape(1);
        F = features.shape(2);
    }
    else if (features.ndim() == 2) {
        T = features.shape(0);
        F = features.shape(1);
    }
    else {
        error() << "Received feature tensor of invalid dim " << features.ndim() << "; should be 2 or 3";
    }

    status_ = interruptible([&] { return searchAlgorithm_->putFeatures({features, T * F}, T); });
    return status_;
}

Core::Expected<Traceback> SearchAlgorithm::getCurrentBestTraceback() {
    TRY(decode());
    return searchTracebackToPythonTraceback(searchAlgorithm_->getCurrentBestTraceback());
}

Core::Expected<Traceback> SearchAlgorithm::getCommonPrefix() {
    TRY(decode());
    lastCommonPrefix_ = searchAlgorithm_->getCommonPrefix();
    if (not lastCommonPrefix_) {
        return Traceback{};
    }
    return searchTracebackToPythonTraceback(lastCommonPrefix_->performTraceback());
}

Core::Status SearchAlgorithm::cutTracesBeforeCommonPrefix() {
    if (not status_.ok()) {
        return status_;
    }
    if (lastCommonPrefix_) {
        searchAlgorithm_->cutTracesBefore(lastCommonPrefix_);
        cutTrace_ = lastCommonPrefix_;
    }
    return Core::Status();
}

Core::Expected<std::vector<Traceback>> SearchAlgorithm::getCurrentNBestList(size_t nBestSize) {
    TRY(decode());
    return searchLatticeToNBestList(searchAlgorithm_->getCurrentBestWordLattice(), lexicon_, latticeHandler_.get(), modelCombination_, nBestSize);
}

Core::Expected<Traceback> SearchAlgorithm::recognizeSegment(py::array_t<f32> const& features, std::string const& name, std::optional<std::vector<s32>> const& initialPrompt, std::optional<std::vector<s32>> const& suffixPrompt, std::optional<std::vector<s32>> const& targetSequence, GroupPrompts const& groupInitialPrompts, GroupPrompts const& groupSuffixPrompts, std::optional<SteeringVectors> const& steering) {
    bool ok = enterSegment(name).ok();
    if (ok) {
        setPrompts(*this, modelCombination_, initialPrompt, suffixPrompt, Nn::defaultSegmentId, groupInitialPrompts, groupSuffixPrompts);
        setTargetSequence(*this, modelCombination_, targetSequence, Nn::defaultSegmentId);
        setSteeringVectors(*this, modelCombination_, steering, Nn::defaultSegmentId);
        ok = putFeatures(features).ok() and finishSegment().ok();
    }
    if (not ok) {
        closeSegmentLog();
        return std::unexpected(status_);
    }
    return getCurrentBestTraceback();
}

Core::Expected<std::vector<Traceback>> SearchAlgorithm::recognizeSegmentNBest(py::array_t<f32> const& features, size_t nBestSize, std::string const& name, std::optional<std::vector<s32>> const& initialPrompt, std::optional<std::vector<s32>> const& suffixPrompt, std::optional<std::vector<s32>> const& targetSequence, GroupPrompts const& groupInitialPrompts, GroupPrompts const& groupSuffixPrompts, std::optional<SteeringVectors> const& steering) {
    bool ok = enterSegment(name).ok();
    if (ok) {
        setPrompts(*this, modelCombination_, initialPrompt, suffixPrompt, Nn::defaultSegmentId, groupInitialPrompts, groupSuffixPrompts);
        setTargetSequence(*this, modelCombination_, targetSequence, Nn::defaultSegmentId);
        setSteeringVectors(*this, modelCombination_, steering, Nn::defaultSegmentId);
        ok = putFeatures(features).ok() and finishSegment().ok();
    }
    if (not ok) {
        closeSegmentLog();
        return std::unexpected(status_);
    }
    return getCurrentNBestList(nBestSize);
}

Core::Status SearchAlgorithm::decode() {
    if (not status_.ok()) {
        return status_;
    }
    Core::Expected<unsigned> numSteps = interruptible([&] { return searchAlgorithm_->decodeManySteps(); });
    if (not numSteps) {
        status_ = numSteps.error();
    }
    return status_;
}

Traceback SearchAlgorithm::searchTracebackToPythonTraceback(Core::Ref<Search::Traceback const> traceback) {
    return ::searchTracebackToPythonTraceback(traceback, static_cast<bool>(cutTrace_));
}

void SearchAlgorithm::closeSegmentLog() {
    if (not segmentOpen_) {
        return;
    }
    clog() << Core::XmlClose("segment");
    segmentOpen_ = false;
    ++segmentIndex_;
}

BatchedSearchAlgorithm::BatchedSearchAlgorithm(const Core::Configuration& c)
        : Core::Component(c),
          latticeHandler_(Flf::Module::instance().createLatticeHandler(config)),
          searchAlgorithm_(Search::Module::instance().createSearchAlgorithmV3(select("search-algorithm"))),
          lexicon_(new Flf::Lexicon(select("lexicon"))),
          modelCombination_(config, searchAlgorithm_->requiredModelCombination(), searchAlgorithm_->requiredAcousticModel(), lexicon_) {
    latticeHandler_->setLexicon(lexicon_);
    searchAlgorithm_->setModelCombination(modelCombination_);
}

Speech::ModelCombination& BatchedSearchAlgorithm::modelCombination() {
    return modelCombination_;
}

size_t BatchedSearchAlgorithm::maxActiveSegments() const {
    return searchAlgorithm_->maxActiveSegments();
}

size_t BatchedSearchAlgorithm::numActiveSegments() const {
    return searchAlgorithm_->numActiveSegments();
}

Core::Expected<BatchedSearchAlgorithm::SegmentHandle> BatchedSearchAlgorithm::addSegment(std::string const& name) {
    return searchAlgorithm_->addSegment(name);
}

Core::Status BatchedSearchAlgorithm::signalNoMoreFeatures(SegmentHandle segment) {
    return searchAlgorithm_->signalNoMoreFeatures(segment);
}

Core::Status BatchedSearchAlgorithm::putFeature(SegmentHandle segment, py::array_t<f32> const& feature) {
    return searchAlgorithm_->putFeature(segment, featureToDataView(*this, feature));
}

Core::Status BatchedSearchAlgorithm::putFeatures(SegmentHandle segment, py::array_t<f32> const& features) {
    auto [dataView, T] = featuresToDataView(*this, features);
    return searchAlgorithm_->putFeatures(segment, dataView, T);
}

Core::Expected<bool> BatchedSearchAlgorithm::decodeStep() {
    return searchAlgorithm_->decodeStep();
}

Core::Expected<unsigned> BatchedSearchAlgorithm::decodeManySteps() {
    return searchAlgorithm_->decodeManySteps();
}

bool BatchedSearchAlgorithm::isFinished(SegmentHandle segment) const {
    return searchAlgorithm_->isFinished(segment);
}

void BatchedSearchAlgorithm::removeSegment(SegmentHandle segment) {
    searchAlgorithm_->removeSegment(segment);
}

std::vector<BatchedSearchAlgorithm::SegmentHandle> BatchedSearchAlgorithm::segments() const {
    return searchAlgorithm_->segments();
}

Traceback BatchedSearchAlgorithm::getCurrentBestTraceback(SegmentHandle segment) {
    return searchTracebackToPythonTraceback(searchAlgorithm_->getCurrentBestTraceback(segment), false);
}

Traceback BatchedSearchAlgorithm::getCommonPrefix(SegmentHandle segment) {
    auto commonPrefix = searchAlgorithm_->getCommonPrefix(segment);
    if (not commonPrefix) {
        return Traceback{};
    }
    return searchTracebackToPythonTraceback(commonPrefix->performTraceback(), false);
}

std::vector<Traceback> BatchedSearchAlgorithm::getCurrentNBestList(SegmentHandle segment, size_t nBestSize) {
    return searchLatticeToNBestList(searchAlgorithm_->getCurrentBestWordLattice(segment), lexicon_, latticeHandler_.get(), modelCombination_, nBestSize);
}

Core::Expected<std::vector<Traceback>> BatchedSearchAlgorithm::recognizeSegments(std::vector<py::array_t<f32>> const& features, std::vector<std::string> const& names, Prompts const& initialPrompts, Prompts const& suffixPrompts, Prompts const& targetSequences, GroupPrompts const& groupInitialPrompts, GroupPrompts const& groupSuffixPrompts, Steering const& steering) {
    std::vector<Traceback> results(features.size());
    TRY(recognizeSegments(features, names, initialPrompts, suffixPrompts, targetSequences, groupInitialPrompts, groupSuffixPrompts, steering, [this, &results](size_t index, SegmentHandle segment) {
        results[index] = getCurrentBestTraceback(segment);
    }));
    return results;
}

Core::Expected<std::vector<std::vector<Traceback>>> BatchedSearchAlgorithm::recognizeSegmentsNBest(std::vector<py::array_t<f32>> const& features, size_t nBestSize, std::vector<std::string> const& names, Prompts const& initialPrompts, Prompts const& suffixPrompts, Prompts const& targetSequences, GroupPrompts const& groupInitialPrompts, GroupPrompts const& groupSuffixPrompts, Steering const& steering) {
    std::vector<std::vector<Traceback>> results(features.size());
    TRY(recognizeSegments(features, names, initialPrompts, suffixPrompts, targetSequences, groupInitialPrompts, groupSuffixPrompts, steering, [this, &results, nBestSize](size_t index, SegmentHandle segment) {
        results[index] = getCurrentNBestList(segment, nBestSize);
    }));
    return results;
}

Core::Status BatchedSearchAlgorithm::recognizeSegments(std::vector<py::array_t<f32>> const&              features,
                                                       std::vector<std::string> const&                   names,
                                                       Prompts const&                                    initialPrompts,
                                                       Prompts const&                                    suffixPrompts,
                                                       Prompts const&                                    targetSequences,
                                                       GroupPrompts const&                               groupInitialPrompts,
                                                       GroupPrompts const&                               groupSuffixPrompts,
                                                       Steering const&                                   steering,
                                                       std::function<void(size_t, SegmentHandle)> const& storeResult) {
    if (not searchAlgorithm_->segments().empty()) {
        error() << "recognize_segments can only be used if no other segments are present in the search";
    }
    if (not names.empty() and names.size() != features.size()) {
        error() << "Got " << names.size() << " segment names for " << features.size() << " segments";
    }
    for (auto const* prompts : {&initialPrompts, &suffixPrompts}) {
        if (*prompts and (*prompts)->size() != features.size()) {
            error() << "Got " << (*prompts)->size() << " prompts for " << features.size() << " segments";
        }
    }
    if (targetSequences and targetSequences->size() != features.size()) {
        error() << "Got " << targetSequences->size() << " target sequences for " << features.size() << " segments";
    }
    if (steering and steering->size() != features.size()) {
        error() << "Got " << steering->size() << " steering entries for " << features.size() << " segments";
    }
    for (auto const* groupPrompts : {&groupInitialPrompts, &groupSuffixPrompts}) {
        for (auto const& [group, prompts] : *groupPrompts) {
            if (prompts.size() != features.size()) {
                error() << "Got " << prompts.size() << " prompts of prompt group \"" << group << "\" for " << features.size() << " segments";
            }
        }
    }

    size_t batchSize = searchAlgorithm_->maxActiveSegments();

    std::vector<std::pair<SegmentHandle, size_t>> activeSegments;  // Handle and input index of all segments in the search
    size_t                                        nextInput = 0ul;

    // Remove all segments from the search after an error, so that it can be used again
    auto failed = [this, &activeSegments](Core::Status const& status) {
        for (auto const& [segment, index] : activeSegments) {
            searchAlgorithm_->removeSegment(segment);
        }
        return status;
    };

    while (nextInput < features.size() or not activeSegments.empty()) {
        // Fill up the batch with new segments
        while (nextInput < features.size() and activeSegments.size() < batchSize) {
            auto addResult = addSegment(names.empty() ? std::string() : names[nextInput]);
            if (not addResult) {
                return failed(addResult.error());
            }
            auto segment = *addResult;
            activeSegments.emplace_back(segment, nextInput);
            setPrompts(*this,
                       modelCombination_,
                       initialPrompts ? std::optional((*initialPrompts)[nextInput]) : std::nullopt,
                       suffixPrompts ? std::optional((*suffixPrompts)[nextInput]) : std::nullopt,
                       segment,
                       promptsOfSegment(groupInitialPrompts, nextInput),
                       promptsOfSegment(groupSuffixPrompts, nextInput));
            setTargetSequence(*this, modelCombination_, targetSequences ? std::optional((*targetSequences)[nextInput]) : std::nullopt, segment);
            setSteeringVectors(*this, modelCombination_, steering ? (*steering)[nextInput] : std::nullopt, segment);
            auto status = putFeatures(segment, features[nextInput]);
            if (status.ok()) {
                status = searchAlgorithm_->signalNoMoreFeatures(segment);
            }
            if (not status.ok()) {
                return failed(status);
            }
            ++nextInput;
        }

        auto anythingChanged = searchAlgorithm_->decodeStep();
        if (not anythingChanged) {
            return failed(anythingChanged.error());
        }

        // Collect the results of finished segments and remove them from the search
        for (auto it = activeSegments.begin(); it != activeSegments.end();) {
            if (searchAlgorithm_->isFinished(it->first)) {
                storeResult(it->second, it->first);
                searchAlgorithm_->removeSegment(it->first);
                it = activeSegments.erase(it);
            }
            else {
                ++it;
            }
        }

        if (not *anythingChanged) {
            return failed(Core::Status(Core::StatusCode::Internal, "Search made no progress although all features of the active segments were passed"));
        }
    }
    return Core::Status();
}
