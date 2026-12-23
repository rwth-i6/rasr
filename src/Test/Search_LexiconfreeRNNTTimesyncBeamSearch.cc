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

#include <memory>
#include <string>
#include <vector>

#include <Nn/LabelScorer/LabelScorer.hh>
#include <Search/Module.hh>
#include <Speech/ModelCombination.hh>
#include <Test/Lexicon.hh>
#include <Test/UnitTest.hh>

namespace {

enum Label : Nn::LabelIndex {
    Blank,
    A,
};

/*
 * Transducer that can emit a single "A", only in the first frame. "" has a score of 2 and "A" a score of 3.1.
 */
class TransducerScorer : public Nn::LabelScorer {
public:
    TransducerScorer()
            : Core::Component(Core::Configuration()),
              Nn::LabelScorer(Core::Configuration(), Nn::TransitionPresetType::TRANSDUCER),
              numFrames_(0ul) {}

    void reset() override {
        numFrames_ = 0ul;
    }
    void         logStatistics() const override {}
    Core::Status signalNoMoreFeatures() override {
        return {};
    }
    Core::Status addInput(Nn::DataView const&) override {
        ++numFrames_;
        return {};
    }
    Core::Expected<Nn::ScoringContextRef> getInitialScoringContext() override {
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext()));
    }
    Core::Expected<Nn::ScoringContextRef> extendedScoringContext(Nn::ScoringContextRef context, Nn::LabelIndex next, Nn::TransitionType) override {
        auto const& base   = dynamic_cast<Nn::SeqStepScoringContext const&>(*context);
        auto        labels = base.labelSeq;
        if (next != Blank) {
            labels.push_back(next);
        }
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext(labels, base.currentStep + (next == Blank ? 1 : 0))));
    }
    Core::Expected<std::optional<Nn::ScoreAccessorRef>> getScoreAccessor(Nn::ScoringContextRef context) override {
        auto const& base = dynamic_cast<Nn::SeqStepScoringContext const&>(*context);
        if (base.currentStep >= numFrames_) {
            return std::optional<Nn::ScoreAccessorRef>();
        }
        bool isFirst      = base.currentStep == 0;
        auto scores       = std::make_shared<std::vector<Search::Score>>(2ul);
        scores->at(Blank) = isFirst ? 2.0 : 0.0;
        scores->at(A)     = isFirst and base.labelSeq.empty() ? 1.1 : 100.0;
        return std::optional<Nn::ScoreAccessorRef>(Core::ref(new Nn::VectorScoreAccessor(scores, base.currentStep)));
    }
    Core::Expected<std::vector<std::optional<Nn::ScoreAccessorRef>>> getScoreAccessors(std::vector<Nn::ScoringContextRef> const& contexts) override {
        std::vector<std::optional<Nn::ScoreAccessorRef>> result;
        for (auto const& context : contexts) {
            result.push_back(TRY(getScoreAccessor(context)));
        }
        return result;
    }

private:
    size_t numFrames_;
};

}  // namespace

class LexiconfreeRNNTTimesyncBeamSearchTest : public Test::ConfigurableFixture {
public:
    void setUp() {
        setParameter("*.type", "lexiconfree-rnnt-timesync-beam-search");
        setParameter("*.max-beam-size", "20");
        setParameter("*.log.channel", "nil");
        setParameter("*.warning.channel", "nil");
    }

protected:
    // Labels of the best hypothesis without blank
    std::string recognize(size_t numFrames) {
        auto lexicon = Core::ref(new Test::Lexicon());
        lexicon->addPhoneme("p", false);
        lexicon->addLemma("<b>", "p", "blank");
        lexicon->addLemma("A", "p");

        Speech::ModelCombination modelCombination(config, Bliss::LexiconRef(lexicon.get()), Core::Ref<Am::AcousticModel>(), Core::Ref<Lm::ScaledLanguageModel>());
        modelCombination.setLabelScorer(Core::Ref<Nn::LabelScorer>(new TransducerScorer()), 0ul);
        std::unique_ptr<Search::SearchAlgorithmV2> search(Search::Module::instance().createSearchAlgorithmV2(config));
        EXPECT_TRUE(search->setModelCombination(modelCombination));

        EXPECT_TRUE(search->enterSegment().ok());
        for (size_t frame = 0ul; frame < numFrames; ++frame) {
            std::shared_ptr<f32 const[]> feature(new f32[1]{0.0f});
            EXPECT_TRUE(search->putFeature(Nn::DataView(feature, 1ul)).ok());
        }
        EXPECT_TRUE(search->finishSegment().ok());

        std::string result;
        auto        traceback = search->getCurrentBestTraceback();
        for (auto const& item : *traceback) {
            if (item.pronunciation and item.pronunciation->lemma() != lexicon->specialLemma("blank")) {
                result += (result.empty() ? "" : " ") + std::string(item.pronunciation->lemma()->preferredOrthographicForm());
            }
        }
        return result;
    }
};

// "" has the better score but "A" the better length-normalized score, so the pruning must keep "A"
TEST_F(Search, LexiconfreeRNNTTimesyncBeamSearchTest, MaximumStableDelayWithLengthNormalization) {
    setParameter("*.length-norm-scale", "1.0");
    EXPECT_EQ(std::string("A"), recognize(10ul));

    setParameter("*.maximum-stable-delay", "3");
    setParameter("*.maximum-stable-delay-pruning-interval", "1");
    EXPECT_EQ(std::string("A"), recognize(10ul));
}
