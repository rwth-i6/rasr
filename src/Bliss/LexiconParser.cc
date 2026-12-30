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
// $Id$

#include "LexiconParser.hh"
#include <Core/CompressedStream.hh>
#include <Core/Parameter.hh>
#include <Core/StringUtilities.hh>
#include <Core/TextStream.hh>

using namespace Bliss;
using namespace Core;

// Note: Features marked "FFE" are placeholders "for furture extensions".

// ===========================================================================
PhonemeInventoryElement::PhonemeInventoryElement(XmlContext* _context, Handler _handler)
        : Precursor("phoneme-inventory", _context, _handler) {
    phoneme_ = 0;

    {  // build schema
        XmlElement* symbol =
                collect(new XmlStringBuilderElement(
                        "symbol", this,
                        XmlStringBuilderElement::handler(&Self::phonemedefSymbol)));

        XmlRegularElement* phoneme = new XmlRegularElementRelay(
                "phoneme", this,
                XmlMixedElementRelay::startHandler(&Self::startPhonemedef),
                XmlMixedElementRelay::endHandler(&Self::endPhonemedef));
        collect(phoneme);
        phoneme->addTransition(initial, 1, symbol);
        phoneme->addTransition(1, 1, symbol);
        phoneme->addTransition(
                1, 2, collect(new XmlStringBuilderElement("variation", this, XmlStringBuilderElement::handler(&Self::phonemedefVariation))));
        phoneme->addTransition(2, 3, collect(new XmlIgnoreElement("features")));  // FFE
        phoneme->addFinalState(1);
        phoneme->addFinalState(2);
        phoneme->addFinalState(3);
        phoneme->ignoreUnknownElements();

        addTransition(initial, initial, phoneme);
        addFinalState(initial);
    }
}

void PhonemeInventoryElement::characters(const char* ch, int len) {
}

void PhonemeInventoryElement::startPhonemedef(const XmlAttributes atts) {
    phoneme_ = product_->newPhoneme();
}

void PhonemeInventoryElement::phonemedefSymbol(const std::string& s) {
    std::string symbol(s);
    stripWhitespace(symbol);

    const Phoneme* test = product_->phoneme(symbol);
    if (test == phoneme_) {
        parser()->warning("Redundant definition of phonetic symbol \"%s\"", symbol.c_str());
    }
    else if (test != 0) {
        parser()->error("Phonetic symbol \"%s\" already assigned to a different phoneme", symbol.c_str());
    }
    else {
        product_->assignSymbol(phoneme_, symbol);
    }
}

void PhonemeInventoryElement::phonemedefVariation(const std::string& s) {
    std::string spec(s);
    stripWhitespace(spec);
    if (spec == std::string("none")) {
        phoneme_->setContextDependent(false);
    }
    else if (spec == std::string("context")) {
        phoneme_->setContextDependent(true);
    }
    else {
        parser()->error("variation must be one of \"none\" or \"context\", \"%s\" given", spec.c_str());
    }
}

void PhonemeInventoryElement::endPhonemedef() {
    phoneme_ = 0;
}

// ===========================================================================

struct Bliss::WeightedPhonemeString {
    std::string phon;
    f32         weight;
    WeightedPhonemeString()
            : weight(1.0) {}
};

class Bliss::PronunciationElement : public Core::XmlBuilderElement<WeightedPhonemeString, XmlEmptyElement, CreateStatic> {
    typedef Core::XmlBuilderElement<WeightedPhonemeString, XmlEmptyElement, CreateStatic> Precursor;

public:
    PronunciationElement(Core::XmlContext*, Handler handler = 0);
    virtual void start(const XmlAttributes atts);
    virtual void characters(const char* ch, int len);
};

void PronunciationElement::start(const Core::XmlAttributes atts) {
    Precursor::start(atts);
    const char* weightStr = atts["weight"];
    const char* scoreStr  = atts["score"];
    if (weightStr && scoreStr) {
        parser()->criticalError("not possible to set both, pronunciation weight and score");
        return;
    }
    f32 weight      = (weightStr) ? atof(weightStr) : 1.0;
    product_.weight = (scoreStr) ? exp(-atof(scoreStr)) : weight;
    if (product_.weight < 0.0) {
        parser()->error("pronunciation weight must be non-negative");
        product_.weight = 0.0;
    }
}

PronunciationElement::PronunciationElement(XmlContext* context, Handler handler)
        : Precursor("phon", context, handler) {}

void PronunciationElement::characters(const char* ch, int len) {
    product_.phon.append(ch, len);
}

// ===========================================================================
const Core::ParameterBool LexiconElement::paramNormalizePronunciation(
        "normalize-pronunciation",
        "normalize pronunciation weights/scores",
        true);

LexiconElement::LexiconElement(
        XmlContext* _context, CreationHandler _newLexicon, const Core::Configuration& c)
        : Precursor("lexicon", _context, _newLexicon) {
    lexicon_                  = 0;
    lemma_                    = 0;
    isNormalizePronunciation_ = paramNormalizePronunciation(c);

    {  // build schema
        addTransition(initial, 1, collect(new PhonemeInventoryElement(this, PhonemeInventoryElement::handler(&Self::addPhonemeInventory))));

        XmlElement* orth = collect(new XmlStringBuilderElement("orth", this, XmlStringBuilderElement::handler(&Self::addOrth)));
        XmlElement* phon = collect(new PronunciationElement(this, PronunciationElement::handler(&Self::addPhon)));

        XmlRegularElement* synt = new XmlRegularElementRelay(
                "synt", this,
                startHandler(&Self::startSynt),
                endHandler(&Self::endSynt));
        collect(synt);
        synt->addTransition(0, 0, collect(new XmlStringBuilderElement("tok", this, XmlStringBuilderElement::handler(&Self::tok))));
        synt->addFinalState(0);

        XmlRegularElement* eval = new XmlRegularElementRelay(
                "eval", this,
                startHandler(&Self::startEval),
                endHandler(&Self::endEval));
        collect(eval);
        eval->addTransition(0, 0, collect(new XmlStringBuilderElement("tok", this, XmlStringBuilderElement::handler(&Self::tok))));
        eval->addFinalState(0);

        XmlRegularElement* lemma = new XmlRegularElementRelay(
                "lemma", this,
                startHandler(&Self::startLemma),
                endHandler(&Self::endLemma));
        collect(lemma);
        lemma->addTransition(initial, 1, orth);
        lemma->addTransition(1, 1, orth);
        lemma->addTransition(1, 2, phon);
        lemma->addTransition(2, 2, phon);
        lemma->addTransition(1, 3, synt);
        lemma->addTransition(2, 3, synt);
        lemma->addTransition(1, 4, eval);
        lemma->addTransition(2, 4, eval);
        lemma->addTransition(3, 4, eval);
        lemma->addTransition(4, 4, eval);
        lemma->addFinalState(1);
        lemma->addFinalState(2);
        lemma->addFinalState(3);
        lemma->addFinalState(4);

        addTransition(0, 1, lemma);
        addTransition(1, 1, lemma);
        addFinalState(0);
        addFinalState(1);
    }
}

void LexiconElement::addPhonemeInventory(std::unique_ptr<PhonemeInventory>& pi) {
    if (product_->phonemeInventory_) {
        parser()->error("Phoneme inventory already defined");
        return;
    }
    product_->setPhonemeInventory(Core::ref(pi.release()));
}

void LexiconElement::startLemma(const XmlAttributes atts) {
    verify(!lemma_);
    const char* c;
    c = atts["name"];
    if (c)
        lemmaName_ = std::string(c);
    c = atts["special"];
    if (c)
        specialLemmaName_ = std::string(c);
}

void LexiconElement::addOrth(const std::string& _orth) {
    std::string orth(_orth);
    normalizeWhitespace(orth);
    suppressTrailingBlank(orth);
    if (specialLemmaName_.empty() && !whitelist_.empty() && (whitelist_.find(orth) == whitelist_.end()))
        return;
    orths_.push_back(orth);
    if (!lemma_) {
        if (!lemmaName_.empty()) {
            std::string name(lemmaName_);
            normalizeWhitespace(lemmaName_);
            suppressTrailingBlank(lemmaName_);
            if (product_->lemma(lemmaName_)) {
                parser()->error("Lemma name \"%s\" already taken", lemmaName_.c_str());
                lemma_ = product_->newLemma();
            }
            else {
                lemma_ = product_->newLemma(lemmaName_);
            }
        }
        else {
            lemma_ = product_->newLemma();
        }
        verify(lemma_);
        if (!specialLemmaName_.empty()) {
            // Several lemmas can be non-words (e.g. different kinds of noise)
            if (specialLemmaName_ != "nonword" && product_->specialLemma(specialLemmaName_))
                parser()->error("Special lemma \"%s\" already defined", specialLemmaName_.c_str());
            else
                product_->defineSpecialLemma(specialLemmaName_, lemma_);
        }
    }
}

void LexiconElement::addPhon(const WeightedPhonemeString& phon) {
    if (!lemma_)
        return;
    if (!product_->phonemeInventory()) {
        parser()->warning(
                "No phoneme inventory defined. Ignoring pronunciation");
        return;
    }

    Core::Expected<Pronunciation*> pron = product_->getPronunciation(phon.phon);
    if (!pron) {
        parser()->error("Could not create pronunciation for %s: %s", phon.phon.c_str(), pron.error().message().c_str());
        return;
    }
    else if (lemma_->hasPronunciation(*pron)) {
        parser()->error("duplicate pronunciation");
        return;
    }

    product_->addPronunciation(lemma_, *pron, phon.weight);
}

void LexiconElement::startTokSeq(const XmlAttributes atts) {
    if (!lemma_)
        return;
    verify(tokSeq_.size() == 0);
}

void LexiconElement::tok(const std::string& _tok) {
    if (!lemma_)
        return;
    std::string tok(_tok);
    normalizeWhitespace(tok);
    suppressTrailingBlank(tok);
    tokSeq_.push_back(tok);
}

void LexiconElement::endTokSeq() {
    if (!lemma_)
        return;
    tokSeq_.clear();
}

void LexiconElement::startSynt(const XmlAttributes atts) {
    if (!lemma_)
        return;
    startTokSeq(atts);
    verify(!lemma_->hasSyntacticTokenSequence());
}

void LexiconElement::endSynt() {
    if (!lemma_)
        return;
    product_->setSyntacticTokenSequence(lemma_, tokSeq_);
    endTokSeq();
}

void LexiconElement::startEval(const XmlAttributes atts) {
    if (!lemma_)
        return;
    startTokSeq(atts);
}

void LexiconElement::endEval() {
    if (!lemma_)
        return;
    product_->addEvaluationTokenSequence(lemma_, tokSeq_);
    endTokSeq();
}

void LexiconElement::endLemma() {
    if (!lemma_)
        return;

    product_->setOrthographicForms(lemma_, orths_);

    if (lemma_->nOrthographicForms() == 0) {
        parser()->warning("Lemma without orthographic form");
    }
    else {
        if (!lemma_->hasName())
            product_->setDefaultLemmaName(lemma_);
        if (!lemma_->hasSyntacticTokenSequence())
            product_->setDefaultSyntacticToken(lemma_);
        if (!lemma_->hasEvaluationTokenSequence())
            product_->setDefaultEvaluationToken(lemma_);
    }

    if (isNormalizePronunciation_)
        product_->normalizePronunciationWeights(lemma_);

    lemmaName_.clear();
    specialLemmaName_.clear();
    orths_.clear();
    lemma_ = 0;
}

// ===========================================================================

namespace {
const Core::ParameterString paramFile(
        "file",
        "file name",
        "");
const Core::ParameterString paramEncoding(
        "encoding",
        "encoding",
        "utf-8");
}  // namespace

void XmlLexiconParser::loadWhitelist(const Core::Configuration& config, Core::StringHashSet& whitelist) {
    std::string filename = paramFile(config);
    if (!filename.empty()) {
        Core::CompressedInputStream* cis = new Core::CompressedInputStream(filename.c_str());
        Core::TextInputStream        is(cis);
        is.setEncoding(paramEncoding(config));
        if (!is)
            criticalError("Failed to open vocab file \"%s\".", filename.c_str());
        std::string s;
        while (Core::getline(is, s) != EOF) {
            if ((s.size() == 0) || (s.at(0) == '#'))
                continue;
            Core::normalizeWhitespace(s);
            Core::suppressTrailingBlank(s);
            whitelist.insert(s);
        }
        if (!whitelist.empty())
            log("Use a vocab list with %d entries.", u32(whitelist.size()));
    }
}

XmlLexiconParser::XmlLexiconParser(const Core::Configuration& c, Lexicon* _lexicon)
        : LexiconParser(),
          XmlSchemaParser(c) {
    lexicon_ = _lexicon;

    // build schema
    LexiconElement* lexElement = new LexiconElement(this, LexiconElement::creationHandler(&Self::pseudoCreateLexicon), c);
    loadWhitelist(select("vocab"), lexElement->whitelist_);
    setRoot(collect(lexElement));
}

// use base class parse function
Core::Status XmlLexiconParser::parseFile(const std::string& filename) {
    if (parser()->Core::XmlSchemaParser::parseFile(filename.c_str()) != 0) {
        return Core::Status(Core::StatusCode::InvalidFileFormat, "Failed to parse lexicon file \"" + filename + "\"");
    }
    return Core::Status();
}

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaBlank(
        "special-lemma-blank",
        "token which is defined as special lemma 'blank'",
        "");

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaSilence(
        "special-lemma-silence",
        "token which is defined as special lemma 'silence'",
        "");

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaUnknown(
        "special-lemma-unknown",
        "token which is defined as special lemma 'unknown'",
        "");

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaSentenceBegin(
        "special-lemma-sentence-begin",
        "token which is defined as special lemma 'sentence-begin'",
        "");

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaSentenceEnd(
        "special-lemma-sentence-end",
        "token which is defined as special lemma 'sentence-end'",
        "");

const Core::ParameterString VocabTextLexiconParser::paramSpecialLemmaSentenceBoundary(
        "special-lemma-sentence-boundary",
        "token which is defined as special lemma 'sentence-boundary'",
        "");

const Core::ParameterStringVector VocabTextLexiconParser::paramSpecialLemmaNonword(
        "special-lemma-nonword",
        "space-separated list of tokens which are defined as special lemma 'nonword' (e.g. noise)",
        " ");

const Core::ParameterStringVector VocabTextLexiconParser::paramEmptyEvalTokens(
        "empty-eval-tokens",
        "space-separated list of tokens which get an empty eval token sequence",
        " ");

const Core::ParameterStringVector VocabTextLexiconParser::paramEmptySyntTokens(
        "empty-synt-tokens",
        "space-separated list of tokens which get an empty synt token sequence",
        " ");

VocabTextLexiconParser::VocabTextLexiconParser(Lexicon* _lexicon)
        : LexiconParser(),
          lexicon_(_lexicon) {
    const Core::Configuration& config = lexicon_->getConfiguration();
    specialLemmas_                    = {
            {"blank", paramSpecialLemmaBlank(config)},
            {"silence", paramSpecialLemmaSilence(config)},
            {"unknown", paramSpecialLemmaUnknown(config)},
            {"sentence-begin", paramSpecialLemmaSentenceBegin(config)},
            {"sentence-end", paramSpecialLemmaSentenceEnd(config)},
            {"sentence-boundary", paramSpecialLemmaSentenceBoundary(config)}};
    for (const auto& token : paramSpecialLemmaNonword(config)) {
        specialLemmas_.emplace_back("nonword", token);
    }
    std::vector<std::string> emptyEvalList = paramEmptyEvalTokens(config);
    std::vector<std::string> emptySyntList = paramEmptySyntTokens(config);
    emptyEval_.insert(emptyEvalList.begin(), emptyEvalList.end());
    emptySynt_.insert(emptySyntList.begin(), emptySyntList.end());
    phonemeInventory_ = Core::Ref(new PhonemeInventory());
}

// parse txt file line by line to a Bliss::Lexicon
// in the first step, the phonemes are created and the phoneme inventory is set
// and afterwards the lemmata can be created from these phonemes
Core::Status VocabTextLexiconParser::parseFile(const std::string& filename) {
    // collect all labels from the file and add them as phonemes to the phoneme inventory
    std::ifstream file(filename);
    if (!file.is_open()) {
        return Core::Status(Core::StatusCode::NotFound, "Failed to open vocab file \"" + filename + "\"");
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty())
            continue;
        createPhoneme(line);
    }

    // set the phoneme inventory
    lexicon_->setPhonemeInventory(phonemeInventory_);
    // iterate over the phonemes in the inventory to create the lemmata in the lexicon
    return createLemmata();
}

// helper function to handle one label and create a corresponding phoneme
void VocabTextLexiconParser::createPhoneme(const std::string& line) {
    std::string symbol(line);
    stripWhitespace(symbol);  // in case there are any unintentional whitespaces
    suppressTrailingBlank(symbol);

    // check if phoneme was already added (if one label appears more than once)
    if (phonemeInventory_->phoneme(symbol)) {
        Core::Application::us()->error("Phoneme \"%s\" was already added to the inventory. It may be duplicated in the lexicon.", symbol.c_str());
    }

    // create a new phoneme
    Phoneme* newPhoneme_ = phonemeInventory_->newPhoneme();
    // set symbol
    phonemeInventory_->assignSymbol(newPhoneme_, symbol);
    // set variation to none
    newPhoneme_->setContextDependent(false);
}

// helper function to create the lemmata
Core::Status VocabTextLexiconParser::createLemmata() {
    // iterate over the phonemes which were assigned to the inventory previously
    auto phonemes = phonemeInventory_->phonemes();
    for (auto it = phonemes.first; it != phonemes.second; ++it) {
        const Phoneme* phoneme = *it;
        std::string    symbol  = phoneme->symbol();

        // make sure that lemma has not been added yet
        verify(!lexicon_->lemma(symbol));

        // create a new lemma
        Lemma* newLemma_ = lexicon_->newLemma();
        // set orth
        lexicon_->setOrthographicForms(newLemma_, {symbol});

        // set phon
        Core::Expected<Pronunciation*> pron = lexicon_->getPronunciation(symbol);
        if (!pron) {
            return pron.error();
        }
        lexicon_->addPronunciation(newLemma_, *pron);
        lexicon_->setDefaultLemmaName(newLemma_);
        // Default eval and synt like a lemma in an XML lexicon without explicit tokens, unless configured as empty.
        // Without eval, every label would be a non-word, e.g. n-best duplicate removal would collapse all paths into one.
        if (emptyEval_.count(symbol)) {
            lexicon_->addEvaluationTokenSequence(newLemma_, std::vector<std::string>());
        }
        else {
            lexicon_->setDefaultEvaluationToken(newLemma_);
        }
        if (emptySynt_.count(symbol)) {
            lexicon_->setSyntacticTokenSequence(newLemma_, std::vector<std::string>());
        }
        else {
            lexicon_->setDefaultSyntacticToken(newLemma_);
        }
        for (const auto& [name, specialSymbol] : specialLemmas_) {
            if (specialSymbol == symbol) {
                lexicon_->defineSpecialLemma(name, newLemma_);
            }
        }
    }

    // configured tokens must be in the vocab
    for (const auto& [name, specialSymbol] : specialLemmas_) {
        if (!specialSymbol.empty() && !lexicon_->lemma(specialSymbol)) {
            return Core::Status(Core::StatusCode::NotFound, "Token \"" + specialSymbol + "\" for special lemma \"" + name + "\" not found in the vocab");
        }
    }
    for (const auto& symbol : emptyEval_) {
        if (!lexicon_->lemma(symbol)) {
            return Core::Status(Core::StatusCode::NotFound, "Token \"" + symbol + "\" for empty eval not found in the vocab");
        }
    }
    for (const auto& symbol : emptySynt_) {
        if (!lexicon_->lemma(symbol)) {
            return Core::Status(Core::StatusCode::NotFound, "Token \"" + symbol + "\" for empty synt not found in the vocab");
        }
    }
    return Core::Status();
}
