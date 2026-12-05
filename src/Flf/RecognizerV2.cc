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
#include "RecognizerV2.hh"

#include <Core/XmlStream.hh>
#include <Fsa/Sort.hh>
#include <Fsa/Types.hh>
#include <Speech/ModelCombination.hh>
#include <chrono>
#include <unordered_set>
#include "LatticeHandler.hh"
#include "Module.hh"

namespace Flf {

NodeRef createRecognizerNodeV2(const std::string& name, const Core::Configuration& config) {
    return NodeRef(new RecognizerNodeV2(name, config));
}

RecognizerNodeV2::RecognizerNodeV2(const std::string& name, const Core::Configuration& config)
        : Node(name, config),
          latticeResultBuffer_(),
          segmentResultBuffer_(),
          status_(),
          resultValid_(false),
          latticeHandler_(Flf::Module::instance().createLatticeHandler(config)),
          searchAlgorithm_(Search::Module::instance().createSearchAlgorithmV2(select("search-algorithm"))),
          modelCombination_() {
    latticeHandler_->setLexicon(Lexicon::us());
    Core::Configuration featureExtractionConfig(config, "feature-extraction");
    DataSourceRef       dataSource = DataSourceRef(Speech::Module::instance().createDataSource(featureExtractionConfig));
    featureExtractor_              = SegmentwiseFeatureExtractorRef(new SegmentwiseFeatureExtractor(featureExtractionConfig, dataSource));
}

void RecognizerNodeV2::recognizeSegment(const Bliss::SpeechSegment* segment) {
    if (!segment->orth().empty()) {
        clog() << Core::XmlOpen("orth") + Core::XmlAttribute("source", "reference")
               << segment->orth()
               << Core::XmlClose("orth");
    }

    segmentResultBuffer_ = SegmentRef(new Flf::Segment(segment));

    // Initialize recognizer and feature extractor
    status_ = searchAlgorithm_->enterSegment();
    if (not status_.ok()) {
        error() << "Recognition of segment " << segment->name() << " failed: " << status_.message();
        return;
    }

    featureExtractor_->enterSegment(segment);
    DataSourceRef dataSource = featureExtractor_->extractor();
    dataSource->initialize(const_cast<Bliss::SpeechSegment*>(segment));

    auto timerStart = std::chrono::steady_clock::now();

    FeatureRef feature;
    dataSource->getData(feature);
    Time startTimestamp = feature->timestamp().startTime();
    Time endTimestamp;

    // Loop over features and perform recognition
    do {
        status_      = searchAlgorithm_->putFeature(feature->mainStream());
        endTimestamp = feature->timestamp().endTime();
    } while (status_.ok() and dataSource->getData(feature));

    if (status_.ok()) {
        status_ = searchAlgorithm_->finishSegment();
    }
    dataSource->finalize();
    featureExtractor_->leaveSegment(segment);

    if (not status_.ok()) {
        error() << "Recognition of segment " << segment->name() << " failed: " << status_.message();
        return;
    }

    // Result processing and logging
    auto traceback = searchAlgorithm_->getCurrentBestTraceback();

    // Searches without LM (e.g. the lexicon-free ones) have no scale to undo
    auto const lmScale = modelCombination_->languageModel() ? modelCombination_->languageModel()->scale() : 1.0;
    auto       lattice = convertSearchLatticeToFlf(
            Lexicon::us(),
            searchAlgorithm_->getCurrentBestWordLattice(),
            latticeHandler_.get(),
            segment->name(),
            lmScale);
    latticeResultBuffer_ = lattice;

    Core::XmlWriter& os(clog());
    os << Core::XmlOpen("traceback");
    traceback->write(os, modelCombination_->lexicon()->phonemeInventory());
    os << Core::XmlClose("traceback");

    os << Core::XmlOpen("orth") + Core::XmlAttribute("source", "recognized");
    for (auto const& tracebackItem : *traceback) {
        if (tracebackItem.pronunciation and tracebackItem.pronunciation->lemma()) {
            os << tracebackItem.pronunciation->lemma()->preferredOrthographicForm() << Core::XmlBlank();
        }
    }
    os << Core::XmlClose("orth");

    auto   timerEnd       = std::chrono::steady_clock::now();
    double duration       = std::chrono::duration<double, std::milli>(timerEnd - timerStart).count();
    double signalDuration = (endTimestamp - startTimestamp) * 1000.;  // convert duration to ms

    clog() << Core::XmlOpen("flf-recognizer-time") + Core::XmlAttribute("unit", "milliseconds") << duration << Core::XmlClose("flf-recognizer-time");
    clog() << Core::XmlOpen("flf-recognizer-rtf") << (duration / signalDuration) << Core::XmlClose("flf-recognizer-rtf");
}

void RecognizerNodeV2::work() {
    clog() << Core::XmlOpen("layer") + Core::XmlAttribute("name", name);
    recognizeSegment(static_cast<const Bliss::SpeechSegment*>(requestData(0)));
    clog() << Core::XmlClose("layer");
    resultValid_ = true;
}

ConstLatticeRef convertSearchLatticeToFlf(LexiconRef lexicon, Core::Ref<const Search::LatticeAdaptor> latticeAdaptor, Flf::LatticeHandler const* handler, std::string segmentName, f32 lmScale) {
    verify(handler);
    // The LM scores of the search lattice are scaled. They are divided by the scale here and the scale is kept in the
    // semiring instead. Besides the LM scores, the LM part of the search lattice also holds everything else a search
    // adds at word ends (e.g. word or unknown-word penalties). With a scale of 0 it cannot be divided, and dropping it
    // would also drop those, so the LM part is kept as it is with a scale of 1 then.
    if (lmScale == 0.0) {
        lmScale = 1.0;
    }
    auto semiring = Semiring::create(Fsa::SemiringTypeTropical, 2);
    semiring->setKey(0, "am");
    semiring->setScale(0, 1.0);
    semiring->setKey(1, "lm");
    semiring->setScale(1, lmScale);

    auto        sentenceEndLabel        = Fsa::Epsilon;
    auto const* specialSentenceEndLemma = lexicon->specialLemma("sentence-end");
    if (specialSentenceEndLemma and specialSentenceEndLemma->nPronunciations() > 0) {
        sentenceEndLabel = specialSentenceEndLemma->pronunciations().first->id();
    }

    if (latticeAdaptor->empty()) {
        return ConstLatticeRef();
    }
    ::Lattice::ConstWordLatticeRef                   lattice    = latticeAdaptor->wordLattice(handler);
    std::shared_ptr<const ::Lattice::WordBoundaries> boundaries = lattice->wordBoundaries();
    Fsa::ConstAutomatonRef                           amFsa      = lattice->part(::Lattice::WordLattice::acousticFsa);
    Fsa::ConstAutomatonRef                           lmFsa      = lattice->part(::Lattice::WordLattice::lmFsa);
    require_(Fsa::isAcyclic(amFsa) && Fsa::isAcyclic(lmFsa));

    StaticBoundariesRef flfBoundaries = StaticBoundariesRef(new StaticBoundaries);
    StaticLatticeRef    flfLattice    = StaticLatticeRef(new StaticLattice);
    flfLattice->setType(Fsa::TypeAcceptor);
    flfLattice->setProperties(Fsa::PropertyAcyclic | PropertyCrossWord, Fsa::PropertyAll);
    flfLattice->setInputAlphabet(lexicon->lemmaPronunciationAlphabet());
    flfLattice->setSemiring(semiring);
    flfLattice->setDescription(Core::form("recog(%s)", segmentName.c_str()));
    flfLattice->setBoundaries(ConstBoundariesRef(flfBoundaries));
    flfLattice->setInitialStateId(0);

    Time timeOffset = (*boundaries)[amFsa->initialStateId()].time();

    // The lattice gets a sentence-end arc into its final state. Searches which hypothesize the sentence end themselves
    // already have one on every path, so for states entered by a sentence-end arc the arc into the final state stays
    // epsilon instead of repeating it.
    std::unordered_set<Fsa::StateId> afterSentenceEnd;
    if (sentenceEndLabel != Fsa::Epsilon) {
        std::unordered_set<Fsa::StateId> visited = {amFsa->initialStateId()};
        Fsa::Stack<Fsa::StateId>         toVisit;
        toVisit.push_back(amFsa->initialStateId());
        while (not toVisit.isEmpty()) {
            Fsa::ConstStateRef state = amFsa->getState(toVisit.pop());
            for (Fsa::State::const_iterator arc = state->begin(); arc != state->end(); ++arc) {
                if (arc->input() == sentenceEndLabel) {
                    afterSentenceEnd.insert(arc->target());
                }
                if (visited.insert(arc->target()).second) {
                    toVisit.push(arc->target());
                }
            }
        }
    }
    auto finalArcLabel = [&](Fsa::StateId stateId) {
        return afterSentenceEnd.count(stateId) ? Fsa::Epsilon : sentenceEndLabel;
    };

    Fsa::Stack<Fsa::StateId>   stateStack;
    Core::Vector<Fsa::StateId> stateIdMap(amFsa->initialStateId() + 1, Fsa::InvalidStateId);
    stateIdMap[amFsa->initialStateId()] = 0;
    stateStack.push_back(amFsa->initialStateId());
    Fsa::StateId nextStateId = 2;
    Time         finalTime   = 0;
    while (not stateStack.isEmpty()) {
        Fsa::StateId stateId = stateStack.pop();
        verify(stateId < stateIdMap.size());
        const ::Lattice::WordBoundary& boundary((*boundaries)[stateId]);
        Fsa::ConstStateRef             amFsaState = amFsa->getState(stateId);
        Fsa::ConstStateRef             lmFsaState = lmFsa->getState(stateId);
        State*                         flfState   = new State(stateIdMap[stateId]);
        flfLattice->setState(flfState);
        flfBoundaries->set(flfState->id(), Boundary(boundary.time() - timeOffset,
                                                    Boundary::Transit(boundary.transit().final, boundary.transit().initial)));
        if (amFsaState->isFinal()) {
            auto scores = semiring->create();
            scores->set(0, amFsaState->weight());
            scores->set(1, static_cast<Score>(lmFsaState->weight()) / lmScale);
            flfState->newArc(1, scores, finalArcLabel(stateId));
            finalTime = std::max(finalTime, boundary.time() - timeOffset);
        }
        for (Fsa::State::const_iterator amArc = amFsaState->begin(), lmArc = lmFsaState->begin(); (amArc != amFsaState->end()) && (lmArc != lmFsaState->end()); ++amArc, ++lmArc) {
            stateIdMap.grow(amArc->target(), Fsa::InvalidStateId);
            if (stateIdMap[amArc->target()] == Fsa::InvalidStateId) {
                stateIdMap[amArc->target()] = nextStateId++;
                stateStack.push(amArc->target());
            }
            Fsa::ConstStateRef targetAmState = amFsa->getState(amArc->target());
            Fsa::ConstStateRef targetLmState = lmFsa->getState(lmArc->target());

            auto scores = semiring->create();
            scores->set(0, amArc->weight());
            scores->set(1, static_cast<Score>(lmArc->weight()) / lmScale);

            if (targetAmState->isFinal() and targetLmState->isFinal() and amArc->input() == Fsa::Epsilon) {
                scores->add(0, Score(targetAmState->weight()));
                scores->add(1, Score(targetLmState->weight()) / lmScale);
                flfState->newArc(1, scores, finalArcLabel(stateId));
            }
            else {
                flfState->newArc(stateIdMap[amArc->target()], scores, amArc->input());
            }
        }
    }
    State* finalState = new State(1);
    finalState->setFinal(semiring->clone(semiring->one()));
    flfLattice->setState(finalState);
    flfBoundaries->set(finalState->id(), Boundary(finalTime));
    return flfLattice;
}

void RecognizerNodeV2::init(std::vector<std::string> const& arguments) {
    modelCombination_ = Core::ref(new Speech::ModelCombination(
            config,
            searchAlgorithm_->requiredModelCombination(),
            searchAlgorithm_->requiredAcousticModel(),
            Lexicon::us()));
    searchAlgorithm_->setModelCombination(*modelCombination_);
    if (not connected(0)) {
        criticalError("Speech segment at port 0 required");
    }
}

void RecognizerNodeV2::sync() {
    latticeResultBuffer_.reset();
    segmentResultBuffer_.reset();
    status_      = Core::Status();
    resultValid_ = false;
}

void RecognizerNodeV2::finalize() {
}

ConstSegmentRef RecognizerNodeV2::sendSegment(RecognizerNodeV2::Port to) {
    if (not resultValid_) {
        work();
    }
    return segmentResultBuffer_;
}

ConstLatticeRef RecognizerNodeV2::sendLattice(RecognizerNodeV2::Port to) {
    if (not resultValid_) {
        work();
    }
    return latticeResultBuffer_;
}

bool RecognizerNodeV2::sendBool(RecognizerNodeV2::Port to) {
    verify(to == 1);
    if (not resultValid_) {
        work();
    }
    return status_.ok();
}

s32 RecognizerNodeV2::sendInt(RecognizerNodeV2::Port to) {
    verify(to == 1);
    if (not resultValid_) {
        work();
    }
    return static_cast<s32>(status_.code());
}

std::string RecognizerNodeV2::sendString(RecognizerNodeV2::Port to) {
    verify(to == 1);
    if (not resultValid_) {
        work();
    }
    return status_.message();
}

}  // namespace Flf
