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

#include <Flf/Map.hh>
#include <Flf/Module.hh>
#include <Flf/NBest.hh>
#include <Flf/RecognizerV2.hh>
#include <Search/Module.hh>
#include <Speech/ModelCombination.hh>

namespace py = pybind11;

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

    auto lattice = searchAlgorithm_->getCurrentBestWordLattice();

    // Searches without LM (e.g. the lexicon-free ones) have no scale to undo
    auto const lmScale = modelCombination_.languageModel() ? modelCombination_.languageModel()->scale() : 1.0;

    // Use Flf functions to convert search lattice to n-best lattice
    auto flfLattice   = convertSearchLatticeToFlf(lexicon_, lattice, latticeHandler_.get(), "", lmScale);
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

Core::Expected<Traceback> SearchAlgorithm::recognizeSegment(py::array_t<f32> const& features, std::string const& name) {
    if (not enterSegment(name).ok() or not putFeatures(features).ok() or not finishSegment().ok()) {
        closeSegmentLog();
        return std::unexpected(status_);
    }
    return getCurrentBestTraceback();
}

Core::Expected<std::vector<Traceback>> SearchAlgorithm::recognizeSegmentNBest(py::array_t<f32> const& features, size_t nBestSize, std::string const& name) {
    if (not enterSegment(name).ok() or not putFeatures(features).ok() or not finishSegment().ok()) {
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
    std::vector<TracebackItem> result;
    result.reserve(traceback->size());

    auto begin    = traceback->begin();
    u32  prevTime = 0;
    if (cutTrace_ and begin != traceback->end()) {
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

void SearchAlgorithm::closeSegmentLog() {
    if (not segmentOpen_) {
        return;
    }
    clog() << Core::XmlClose("segment");
    segmentOpen_ = false;
    ++segmentIndex_;
}
