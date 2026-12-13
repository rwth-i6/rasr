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

/*
 * Tests for `llm-labelsync-beam-search` with the deterministic toy LLM of `LlmHelpers.hh`. The label scorer reads
 * the scores of search step i from input frame i.
 */

#include <Test/Lexicon.hh>
#include <Test/LlmHelpers.hh>
#include <Test/UnitTest.hh>

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Nn/LabelScorer/NoOpLabelScorer.hh>
#include <Search/LlmLabelsyncBeamSearch/LlmLabelsyncBeamSearch.hh>
#include <Speech/ModelCombination.hh>

using Test::pieceLexicon;
using Test::registerToyLlm;
using Test::suppressed;
using Test::ToyLlm;

class LlmLabelsyncSearchTest : public Test::ConfigurableFixture {
public:
    void setUp();
    void tearDown();

protected:
    void        buildSearch();
    std::string decode(std::vector<std::map<std::string, f32>> const& stepScores);

    std::vector<std::string>                        labels_;
    Core::Ref<Test::Lexicon>                        lexicon_;
    Core::Ref<Speech::ModelCombination>             modelCombination_;
    std::unique_ptr<Search::LlmLabelsyncBeamSearch> search_;
};

void LlmLabelsyncSearchTest::setUp() {
    registerToyLlm();
    ToyLlm::clear();
    labels_ = {"</s>", WORD_START "the", WORD_START "cat"};
    setParameter("*.sentence-end-label-index", "0");
    setParameter("*.max-beam-size", "4");
    setParameter("*.score-threshold", "100");
    setParameter("*.label-scorer.transition-preset", "aed");
    setParameter("*.llm.type", "toy");
}

void LlmLabelsyncSearchTest::tearDown() {
    search_.reset();
    modelCombination_.reset();
    lexicon_.reset();
}

void LlmLabelsyncSearchTest::buildSearch() {
    lexicon_ = pieceLexicon(labels_);
    Bliss::LexiconRef const lexiconRef(lexicon_.get());
    modelCombination_ = Core::ref(new Speech::ModelCombination(config, lexiconRef, Core::Ref<Am::AcousticModel>(), Core::Ref<Lm::ScaledLanguageModel>()));
    modelCombination_->setLabelScorer(Core::ref(new Nn::StepwiseNoOpLabelScorer(select("label-scorer"))), 0ul);

    search_ = std::make_unique<Search::LlmLabelsyncBeamSearch>(config);
    search_->setModelCombination(*modelCombination_);
}

// Labels along the best traceback, joined by blanks
std::string LlmLabelsyncSearchTest::decode(std::vector<std::map<std::string, f32>> const& stepScores) {
    search_->enterSegment();
    for (auto const& scores : stepScores) {
        std::shared_ptr<f32[]> frame(new f32[labels_.size()]);
        std::fill(frame.get(), frame.get() + labels_.size(), suppressed);
        for (auto const& [label, score] : scores) {
            auto it = std::find(labels_.begin(), labels_.end(), label);
            require(it != labels_.end());
            frame[it - labels_.begin()] = score;
        }
        search_->putFeature(Nn::DataView(std::shared_ptr<f32 const[]>(frame), labels_.size()));
    }
    search_->finishSegment();

    std::string result;
    auto        traceback = search_->getCurrentBestTraceback();
    for (auto const& item : *traceback) {
        if (item.pronunciation == nullptr) {
            continue;
        }
        if (not result.empty()) {
            result += " ";
        }
        result += item.pronunciation->lemma()->preferredOrthographicForm().str();
    }
    return result;
}

/*
 * Before the LLM, ending after "the" scores worse than continuing with "cat". The LLM then makes "the cat" much more
 * expensive, which only the sentence-end extension can reveal if it survives the pruning before the LLM.
 */
static std::vector<std::map<std::string, f32>> const sentenceEndBehindLabel = {
        {{WORD_START "the", 0.0f}},
        {{WORD_START "cat", 0.0f}, {"</s>", 1.0f}},
        {{"</s>", 0.0f}}};

static void setCatExpensive() {
    ToyLlm::bigramCosts = {{{"<s>", "the"}, 1.0}, {{"the", "</s>"}, 0.5}, {{"the", " cat"}, 20.0}, {{" cat", "</s>"}, 0.5}};
}

TEST_F(Search, LlmLabelsyncSearchTest, SeparatePruningKeepsSentenceEndBeforeLlm) {
    setParameter("*.pruning-strategy-type", "separate");
    setParameter("*.pre-llm-max-beam-size", "1");
    buildSearch();
    setCatExpensive();
    EXPECT_EQ(decode(sentenceEndBehindLabel), std::string(WORD_START "the </s>"));
}

TEST_F(Search, LlmLabelsyncSearchTest, JointPruningBeforeLlmKeepsOnlyTheBestExtension) {
    setParameter("*.pruning-strategy-type", "joint");
    setParameter("*.pre-llm-max-beam-size", "1");
    buildSearch();
    setCatExpensive();
    EXPECT_EQ(decode(sentenceEndBehindLabel), std::string(WORD_START "the " WORD_START "cat </s>"));
}

TEST_F(Search, LlmLabelsyncSearchTest, SeparatePreLlmThresholdComparesSentenceEndsWithSentenceEnds) {
    // The sentence end after "the" is 1.0 worse than "cat" before the LLM, but it is the best sentence end
    setParameter("*.pruning-strategy-type", "separate");
    setParameter("*.pre-llm-score-threshold", "0.5");
    buildSearch();
    setCatExpensive();
    EXPECT_EQ(decode(sentenceEndBehindLabel), std::string(WORD_START "the </s>"));
}

TEST_F(Search, LlmLabelsyncSearchTest, JointPreLlmThresholdComparesSentenceEndsWithAllExtensions) {
    setParameter("*.pruning-strategy-type", "joint");
    setParameter("*.pre-llm-score-threshold", "0.5");
    buildSearch();
    setCatExpensive();
    EXPECT_EQ(decode(sentenceEndBehindLabel), std::string(WORD_START "the " WORD_START "cat </s>"));
}
