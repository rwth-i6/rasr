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
#include <fstream>
#include <utility>
#include <vector>

#include <Bliss/LexiconParser.hh>
#include <Test/File.hh>
#include <Test/UnitTest.hh>

namespace Bliss {

namespace {

// Writes `vocab` to a file and parses it with the given lexicon parameters
std::pair<Core::Ref<Lexicon>, Core::Status> parse(std::string const& vocab, std::vector<std::pair<std::string, std::string>> const& params) {
    Core::Configuration config;
    for (auto const& [name, value] : params) {
        config.set("*.lexicon." + name, value);
    }
    Core::Ref<Lexicon> lexicon = Core::ref(new Lexicon(Core::Configuration(config, "lexicon")));
    Test::Directory    dir;
    std::string        path = Test::File(dir, "vocab.txt").path();
    std::ofstream(path.c_str()) << vocab;
    VocabTextLexiconParser parser(lexicon.get());
    Core::Status           status = parser.parseFile(path);
    return {lexicon, status};
}

}  // namespace

TEST(Bliss, VocabTextLexiconParser, Load) {
    auto [lexicon, status] = parse("<blank>\nA\nB\n", {{"special-lemma-blank", "<blank>"}, {"empty-eval-tokens", "<blank>"}, {"empty-synt-tokens", "B"}});
    CPPUNIT_ASSERT_MESSAGE(status.message(), status.ok());
    EXPECT_EQ(lexicon->nLemmas(), u32(3));

    for (std::string symbol : {"<blank>", "A", "B"}) {
        const Lemma* lemma = lexicon->lemma(symbol);
        EXPECT_TRUE(lemma != nullptr);
        EXPECT_EQ(std::string(lemma->preferredOrthographicForm()), symbol);

        // one pronunciation with the label as only phoneme
        Lemma::LemmaPronunciationRange prons = lemma->pronunciations();
        EXPECT_TRUE(prons.first != prons.second);
        const Pronunciation* pron = prons.first->pronunciation();
        EXPECT_EQ(pron->length(), u32(1));
        EXPECT_EQ(std::string(lexicon->phonemeInventory()->phoneme((*pron)[0])->symbol()), symbol);

        // empty synt for B, default synt token otherwise
        EXPECT_TRUE(lemma->hasSyntacticTokenSequence());
        const SyntacticTokenSequence& synt = lemma->syntacticTokenSequence();
        if (symbol == "B") {
            EXPECT_EQ(synt.length(), size_t(0));
        }
        else {
            EXPECT_EQ(synt.length(), size_t(1));
            EXPECT_EQ(std::string(synt[0]->symbol().str()), symbol);
        }

        // empty eval for <blank>, default eval token otherwise
        EXPECT_EQ(lemma->nEvaluationTokenSequences(), u32(1));
        const EvaluationTokenSequence& eval = *lemma->evaluationTokenSequences().first;
        if (symbol == "<blank>") {
            EXPECT_EQ(eval.length(), size_t(0));
        }
        else {
            EXPECT_EQ(eval.length(), size_t(1));
            EXPECT_EQ(std::string(eval[0]->symbol().str()), symbol);
        }
    }

    EXPECT_TRUE(lexicon->specialLemma("blank") == lexicon->lemma("<blank>"));
    EXPECT_EQ(lexicon->getSpecialLemmaName(lexicon->lemma("<blank>")), std::string("blank"));
    EXPECT_EQ(lexicon->getSpecialLemmaName(lexicon->lemma("A")), std::string(""));
    EXPECT_TRUE(lexicon->specialLemma("sentence-end") == nullptr);
}

TEST(Bliss, VocabTextLexiconParser, UnknownSpecialLemmaToken) {
    EXPECT_EQ(parse("<blank>\nA\n", {{"special-lemma-blank", "<b>"}}).second.code(), Core::StatusCode::NotFound);
}

TEST(Bliss, VocabTextLexiconParser, UnknownEmptyEvalToken) {
    EXPECT_EQ(parse("<blank>\nA\n", {{"empty-eval-tokens", "<blank> C"}}).second.code(), Core::StatusCode::NotFound);
}

}  // namespace Bliss
