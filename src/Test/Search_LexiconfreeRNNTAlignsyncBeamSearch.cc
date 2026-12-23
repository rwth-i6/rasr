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

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <Fsa/Basic.hh>
#include <Lattice/LatticeAdaptor.hh>
#include <Nn/LabelScorer/LabelScorer.hh>
#include <Nn/LabelScorer/TransitionLabelScorer.hh>
#include <Search/Module.hh>
#include <Speech/ModelCombination.hh>
#include <Test/Lexicon.hh>
#include <Test/UnitTest.hh>

namespace {

enum Label : Nn::LabelIndex {
    Blank,
    A,
    B,
    C,
    SentenceEnd,
    numLabels,
};

constexpr Search::Score unlikely = 100.0;

using Labels = std::vector<Nn::LabelIndex>;

// Score of `next` in `frame` after the non-blank labels `history`
using ScoreFunction = std::function<Search::Score(Labels const& history, size_t frame, Nn::LabelIndex next)>;

/*
 * Provides a view of the labels only, so the score of blank has to be looked up separately
 */
class LabelViewScoreAccessor : public Nn::VectorScoreAccessor {
public:
    LabelViewScoreAccessor(std::shared_ptr<std::vector<Search::Score>> scores, Nn::TimeframeIndex time)
            : Nn::VectorScoreAccessor(scores, time), labels_{A, B, C}, labelScores_{scores->at(A), scores->at(B), scores->at(C)} {}

    std::optional<Nn::ScoreSpan> getScores() const override {
        return Nn::ScoreSpan(std::span<Nn::LabelIndex const>(labels_), Nn::ScoreTerm{.scores = labelScores_});
    }

private:
    Labels                     labels_;
    std::vector<Search::Score> labelScores_;
};

/*
 * Transducer whose scores are given by a function. Labels stay in the current frame, blank moves to the next one.
 */
class TransducerScorer : public Nn::LabelScorer {
public:
    TransducerScorer(ScoreFunction score, size_t historyLength, size_t maxFrames = 1000ul, Nn::TransitionPresetType transitions = Nn::TransitionPresetType::TRANSDUCER)
            : Core::Component(Core::Configuration()),
              Nn::LabelScorer(Core::Configuration(), transitions),
              longestScoredHistory(0ul),
              viewCoversBlank(true),
              numStatisticsLogged(0ul),
              score_(std::move(score)),
              historyLength_(historyLength),
              maxFrames_(maxFrames),
              numFrames_(0ul) {}

    size_t longestScoredHistory;
    bool   viewCoversBlank;

    mutable size_t numStatisticsLogged;

    void reset() override {
        numFrames_           = 0ul;
        longestScoredHistory = 0ul;
    }
    void logStatistics() const override {
        ++numStatisticsLogged;
    }
    Core::Status signalNoMoreFeatures() override {
        return {};
    }
    Core::Status addInput(Nn::DataView const&) override {
        numFrames_ = std::min(numFrames_ + 1ul, maxFrames_);
        return {};
    }
    Core::Expected<Nn::ScoringContextRef> getInitialScoringContext() override {
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext()));
    }
    Core::Expected<Nn::ScoringContextRef> extendedScoringContext(Nn::ScoringContextRef context, Nn::LabelIndex next, Nn::TransitionType) override {
        auto const& base = dynamic_cast<Nn::SeqStepScoringContext const&>(*context);
        if (next == Blank) {
            return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext(base.labelSeq, base.currentStep + 1)));
        }
        Labels history = base.labelSeq;
        history.push_back(next);
        if (history.size() > historyLength_) {
            history.erase(history.begin());
        }
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext(history, base.currentStep)));
    }
    Core::Expected<std::optional<Nn::ScoreAccessorRef>> getScoreAccessor(Nn::ScoringContextRef context) override {
        auto const& base = dynamic_cast<Nn::SeqStepScoringContext const&>(*context);
        if (base.currentStep >= numFrames_) {
            return std::optional<Nn::ScoreAccessorRef>();
        }
        longestScoredHistory = std::max(longestScoredHistory, base.labelSeq.size());
        auto scores          = std::make_shared<std::vector<Search::Score>>();
        for (Nn::LabelIndex next = 0; next < numLabels; ++next) {
            scores->push_back(score_(base.labelSeq, base.currentStep, next));
        }
        if (not viewCoversBlank) {
            return std::optional<Nn::ScoreAccessorRef>(Core::ref(new LabelViewScoreAccessor(scores, base.currentStep)));
        }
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
    ScoreFunction score_;
    size_t        historyLength_;
    size_t        maxFrames_;  // Further inputs are ignored
    size_t        numFrames_;
};

/*
 * Language model that only scores the sentence end, given the previous labels. Always able to score.
 */
class SentenceEndScorer : public Nn::LabelScorer {
public:
    SentenceEndScorer(std::function<Search::Score(Labels const&)> score)
            : Core::Component(Core::Configuration()),
              Nn::LabelScorer(Core::Configuration(), Nn::TransitionPresetType::LM),
              score_(std::move(score)) {}

    void         reset() override {}
    void         logStatistics() const override {}
    Core::Status signalNoMoreFeatures() override {
        return {};
    }
    Core::Status addInput(Nn::DataView const&) override {
        return {};
    }
    Core::Expected<Nn::ScoringContextRef> getInitialScoringContext() override {
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext()));
    }
    Core::Expected<Nn::ScoringContextRef> extendedScoringContext(Nn::ScoringContextRef context, Nn::LabelIndex next, Nn::TransitionType) override {
        Labels history = dynamic_cast<Nn::SeqStepScoringContext const&>(*context).labelSeq;
        if (next != Blank) {
            history.push_back(next);
        }
        return Nn::ScoringContextRef(Core::ref(new Nn::SeqStepScoringContext(history, 0)));
    }
    Core::Expected<std::optional<Nn::ScoreAccessorRef>> getScoreAccessor(Nn::ScoringContextRef context) override {
        auto scores            = std::make_shared<std::vector<Search::Score>>(numLabels, 0.0);
        (*scores)[SentenceEnd] = score_(dynamic_cast<Nn::SeqStepScoringContext const&>(*context).labelSeq);
        return std::optional<Nn::ScoreAccessorRef>(Core::ref(new Nn::VectorScoreAccessor(scores, 0)));
    }
    Core::Expected<std::vector<std::optional<Nn::ScoreAccessorRef>>> getScoreAccessors(std::vector<Nn::ScoringContextRef> const& contexts) override {
        std::vector<std::optional<Nn::ScoreAccessorRef>> result;
        for (auto const& context : contexts) {
            result.push_back(TRY(getScoreAccessor(context)));
        }
        return result;
    }

private:
    std::function<Search::Score(Labels const&)> score_;
};

}  // namespace

class LexiconfreeRNNTAlignsyncBeamSearchTest : public Test::ConfigurableFixture {
public:
    void setUp() {
        setParameter("*.type", "lexiconfree-rnnt-alignsync-beam-search");
        setParameter("*.max-beam-size", "20");
        setParameter("*.enable-histogram-pruning", "false");
        setParameter("*.log.channel", "nil");
        setParameter("*.warning.channel", "nil");
        blankSpecial_       = "blank";
        sentenceEndSpecial_ = "";
        historyLength_      = 100ul;
        transitions_        = Nn::TransitionPresetType::TRANSDUCER;
    }

protected:
    // Labels in the traceback, including blank and sentence end, e.g. "A B <b>"
    std::string labels() const {
        std::string result;
        auto        traceback = search_->getCurrentBestTraceback();
        for (auto const& item : *traceback) {
            if (item.pronunciation) {
                result += (result.empty() ? "" : " ") + std::string(item.pronunciation->lemma()->preferredOrthographicForm());
            }
        }
        return result;
    }

    // Same without blank
    std::string output() const {
        std::string result;
        auto        traceback = search_->getCurrentBestTraceback();
        for (auto const& item : *traceback) {
            if (item.pronunciation and item.pronunciation->lemma() != lexicon_->specialLemma("blank")) {
                result += (result.empty() ? "" : " ") + std::string(item.pronunciation->lemma()->preferredOrthographicForm());
            }
        }
        return result;
    }

    Search::Score score() const {
        return search_->getCurrentBestTraceback()->back().score;
    }

    void create(ScoreFunction score, std::function<Search::Score(Labels const&)> sentenceEndScore) {
        create(std::move(score), Core::ref(new SentenceEndScorer(std::move(sentenceEndScore))));
    }

    void create(ScoreFunction score, Core::Ref<Nn::LabelScorer> secondScorer = {}) {
        lexicon_ = Core::ref(new Test::Lexicon());
        lexicon_->addPhoneme("p", false);
        lexicon_->addLemma("<b>", "p", blankSpecial_);
        lexicon_->addLemma("A", "p");
        lexicon_->addLemma("B", "p");
        lexicon_->addLemma("C", "p");
        lexicon_->addLemma("</s>", "p", sentenceEndSpecial_);

        if (secondScorer) {
            setParameter("*.num-label-scorers", "2");
            setParameter("*.max-beam-size", "20 20");
        }
        modelCombination_ = Core::ref(new Speech::ModelCombination(config, Bliss::LexiconRef(lexicon_.get()), Core::Ref<Am::AcousticModel>(), Core::Ref<Lm::ScaledLanguageModel>()));
        scorer_           = Core::ref(new TransducerScorer(std::move(score), historyLength_, 1000ul, transitions_));
        modelCombination_->setLabelScorer(scorer_, 0ul);
        if (secondScorer) {
            modelCombination_->setLabelScorer(secondScorer, 1ul);
        }

        search_.reset(Search::Module::instance().createSearchAlgorithmV2(config));
        search_->setModelCombination(*modelCombination_);
    }

    void putFrame() {
        std::shared_ptr<f32 const[]> feature(new f32[1]{0.0f});
        EXPECT_TRUE(search_->putFeature(Nn::DataView(feature, 1ul)).ok());
    }

    void recognize(size_t numFrames) {
        EXPECT_TRUE(search_->enterSegment().ok());
        for (size_t frame = 0ul; frame < numFrames; ++frame) {
            putFrame();
        }
        EXPECT_TRUE(search_->finishSegment().ok());
    }

    std::string                                blankSpecial_;
    std::string                                sentenceEndSpecial_;
    size_t                                     historyLength_;
    Nn::TransitionPresetType                   transitions_;  // Transitions scored by the first label scorer
    Core::Ref<Test::Lexicon>                   lexicon_;
    Core::Ref<TransducerScorer>                scorer_;
    Core::Ref<Speech::ModelCombination>        modelCombination_;
    std::unique_ptr<Search::SearchAlgorithmV2> search_;
};

// The best hypothesis needs more steps than the others, which reach the segment end before
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, LongerHypothesisWins) {
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return history == Labels{A, B} ? 1.0 : 10.0;
        }
        return next == (history.empty() ? A : B) and history.size() < 2 ? 1.0 : unlikely;
    });
    recognize(1ul);
    EXPECT_EQ(std::string("A B <b>"), labels());
    EXPECT_DOUBLE_EQ(3.0, score(), 1e-4);
}

// The best hypothesis has reached the segment end while others are still extended
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, ShorterHypothesisWins) {
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 1.0 : 3.0;
    });
    recognize(2ul);
    EXPECT_EQ(std::string("<b>"), labels());
    EXPECT_DOUBLE_EQ(2.0, score(), 1e-4);
}

// With a joint beam of size 2, the terminated hypotheses "" and "A" would displace "A B C" in the third step
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, TerminatedHypothesesDontTakeBeamSlots) {
    setParameter("*.max-beam-size", "2");
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return history.empty() ? 1.0 : (history == Labels{A} ? 0.0 : (history == Labels{A, B, C} ? -20.0 : unlikely));
        }
        return history.size() < 3 and next == A + static_cast<Nn::LabelIndex>(history.size()) ? (history.empty() ? 2.0 : 4.0) : unlikely;
    });
    recognize(1ul);
    EXPECT_EQ(std::string("A B C"), output());
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, ScoreThresholdIsRelativeToTerminatedHypotheses) {
    setParameter("*.score-threshold", "2.5");
    setParameter("*.max-labels-per-timeframe", "8");
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 0.0 : (next == A ? 1.0 : unlikely);
    });
    recognize(1ul);
    EXPECT_EQ(std::string("<b>"), labels());
    // "A A A" with score 3 is within the threshold of the best other active hypothesis, but not of the terminated one
    EXPECT_EQ(2ul, scorer_->longestScoredHistory);
}

// Hypotheses that can't be scored before the next frame arrives must neither be dropped nor terminated
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, ResultDoesNotDependOnChunking) {
    ScoreFunction scores = [](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (history.size() < 3 and next == A + static_cast<Nn::LabelIndex>(history.size())) {
            return history.size() == frame ? 0.5 : 4.0;
        }
        return next == Blank ? 1.0 : 5.0;
    };
    setParameter("*.max-beam-size", "3");
    create(scores);
    recognize(4ul);
    std::string expectedLabels = labels();
    auto        expectedScore  = score();
    EXPECT_EQ(std::string("<b>"), labels());

    create(scores);
    EXPECT_TRUE(search_->enterSegment().ok());
    for (size_t frame = 0ul; frame < 4ul; ++frame) {
        putFrame();
        EXPECT_TRUE(search_->decodeManySteps().has_value());
    }
    EXPECT_TRUE(search_->finishSegment().ok());
    EXPECT_EQ(expectedLabels, labels());
    EXPECT_DOUBLE_EQ(expectedScore, score(), 1e-4);
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, LimitsLabelsPerFrame) {
    setParameter("*.max-labels-per-timeframe", "2");
    create([](Labels const&, size_t frame, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 5.0 : (next == A ? (frame == 0 ? -1.0 : -0.5) : unlikely);
    });
    recognize(2ul);
    EXPECT_EQ(std::string("A A <b> A A <b>"), labels());
}

// The sentence end is scored once the hypothesis has no more frames, also by label scorers that aren't acoustic
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, SentenceEndIsScoredAtTermination) {
    sentenceEndSpecial_ = "sentence-end";
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        if (next == SentenceEnd) {
            return -50.0;  // must not be used, the sentence end is no label of the transducer
        }
        return next == Blank ? 0.0 : (next == A and history.empty() ? 1.0 : unlikely); },
           [](Labels const& history) -> Search::Score {
               return history.empty() ? 7.0 : 2.0;
           });
    recognize(2ul);
    EXPECT_EQ(std::string("A </s>"), output());
    EXPECT_DOUBLE_EQ(3.0, score(), 1e-4);
}

// A hypothesis can't win without its sentence end, even if it is better than the others before that
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, ImpossibleSentenceEnd) {
    sentenceEndSpecial_ = "sentence-end";
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score { return next == Blank ? 0.0 : (next == A and history.empty() ? 1.0 : unlikely); },
           [](Labels const& history) -> Search::Score {
               return history.empty() ? Core::Type<Search::Score>::max : 2.0;
           });
    recognize(1ul);
    EXPECT_EQ(std::string("A </s>"), output());
    EXPECT_DOUBLE_EQ(3.0, score(), 1e-4);
}

// Which hypothesis is kept is not specified
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, OnlyImpossibleSentenceEnds) {
    sentenceEndSpecial_ = "sentence-end";
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score { return next == Blank ? 0.0 : unlikely; },
           [](Labels const&) {
               return Core::Type<Search::Score>::max;
           });
    recognize(1ul);
    EXPECT_FALSE(labels().empty());
    EXPECT_EQ(std::string::npos, labels().find("</s>"));
    EXPECT_TRUE(score() < Core::Type<Search::Score>::max);
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, TerminatesWhenAnyLabelScorerHasNoMoreFrames) {
    ScoreFunction scores = [](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 1.0 : unlikely;
    };
    create(scores, Core::Ref<Nn::LabelScorer>(new TransducerScorer(scores, historyLength_, 1ul)));
    recognize(3ul);
    EXPECT_EQ(std::string("<b>"), labels());
    EXPECT_EQ(1ul, size_t(search_->getCurrentBestTraceback()->back().time));
    EXPECT_DOUBLE_EQ(2.0, score(), 1e-4);
}

// If "A <b> <b>" and "<b> A <b>" aren't merged, they push "<b> <b> <b>" out of the beam
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, RecombinesAlignmentsOfSameLabels) {
    setParameter("*.max-beam-size", "3");
    create([](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return frame == 3 and not history.empty() ? 50.0 : (history.empty() and frame == 2 ? 3.0 : 1.0);
        }
        return next == A and history.empty() ? 1.0 : unlikely;
    });
    recognize(4ul);
    EXPECT_EQ(std::string("<b>"), labels());
}

// "<b> A" is better than "A <b>", but the next blank is a cheap blank loop only for the latter
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, RecombinationRespectsTransitionScores) {
    setParameter("*.transitions.label-to-blank-score", "2.0");
    setParameter("*.transitions.blank-loop-score", "-1.0");
    create([](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return frame == 1 and history.empty() ? unlikely : 0.0;
        }
        return next == A and history.empty() ? (frame == 0 ? 1.2 : 1.0) : unlikely;
    },
           Core::Ref<Nn::LabelScorer>(new Nn::TransitionLabelScorer(select("transitions"))));
    recognize(2ul);
    EXPECT_EQ(std::string("A <b>"), labels());
    EXPECT_DOUBLE_EQ(2.2, score(), 1e-4);
}

// "<b> A" is better than "A <b>" but can emit one label less in the second frame
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, RecombinationRespectsRemainingLabels) {
    setParameter("*.max-labels-per-timeframe", "2");
    create([](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return frame == 1 and history != Labels{A, B, C} ? unlikely : 0.0;
        }
        if (next == A and history.empty()) {
            return frame == 0 ? 1.5 : 1.0;
        }
        return frame == 1 and (history == Labels{A} ? next == B : history == Labels{A, B} and next == C) ? 1.0 : unlikely;
    });
    recognize(2ul);
    EXPECT_EQ(std::string("A <b> B C <b>"), labels());
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, RecombinationModes) {
    // Two alignments of "A" with a score of 1 each, the others are unlikely
    ScoreFunction scores = [](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return frame == 1 and history.empty() ? unlikely : 0.0;
        }
        return next == A and history.empty() ? 1.0 : unlikely;
    };
    // The alignments are recombined in the last step or two steps before
    for (size_t numFrames : {2ul, 4ul}) {
        setParameter("*.recombination-mode", "viterbi");
        create(scores);
        recognize(numFrames);
        EXPECT_EQ(std::string("A"), output());
        EXPECT_DOUBLE_EQ(1.0, score(), 1e-4);

        setParameter("*.recombination-mode", "sum");
        create(scores);
        recognize(numFrames);
        EXPECT_EQ(std::string("A"), output());
        EXPECT_DOUBLE_EQ(1.0 - std::log(2.0), score(), 1e-4);
    }
}

// The scoring context doesn't tell "A" and "B" apart, but their probabilities must not be summed
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, SumRecombinationKeepsDifferentOutputsApart) {
    historyLength_ = 0ul;
    setParameter("*.recombination-mode", "sum");
    setParameter("*.max-labels-per-timeframe", "1");
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 0.5 : (next == A ? -1.0 : (next == B ? -0.9 : unlikely));
    });
    recognize(1ul);
    EXPECT_EQ(std::string("A"), output());
    EXPECT_DOUBLE_EQ(-0.5, score(), 1e-4);
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, LengthNormalization) {
    // "" has score 2, "A" has score 3
    ScoreFunction scores = [](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? 2.0 : (next == A and history.empty() ? 1.0 : unlikely);
    };
    create(scores);
    recognize(1ul);
    EXPECT_EQ(std::string(""), output());

    setParameter("*.length-norm-scale", "1.0");
    create(scores);
    recognize(1ul);
    EXPECT_EQ(std::string("A"), output());
}

// "B A" has a worse score than "A" but a better length-normalized score. Both have the same scoring context.
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, RecombinationUsesLengthNormalization) {
    historyLength_ = 1ul;
    setParameter("*.length-norm-scale", "1.0");
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return history == Labels{A} ? 2.0 : unlikely;
        }
        if (history.empty()) {
            return next == A ? 1.0 : (next == B ? 0.5 : unlikely);
        }
        return history == Labels{B} and next == A ? 1.0 : unlikely;
    });
    recognize(1ul);
    EXPECT_EQ(std::string("B A"), output());
}

// The threshold is given for the full scores. After the first step, "" is behind "A" by 3 in the full and the normalized
// score, where the threshold corresponds to half its value for the length of "A".
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, ScoreThresholdWithLengthNormalization) {
    ScoreFunction scores = [](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return not history.empty() ? 1.0 : (frame == 0 ? 3.0 : -20.0);
        }
        return next == A and history.empty() and frame == 0 ? 0.0 : unlikely;
    };
    setParameter("*.length-norm-scale", "1.0");
    setParameter("*.score-threshold", "4.0");
    create(scores);
    recognize(2ul);
    EXPECT_EQ(std::string("A"), output());

    setParameter("*.score-threshold", "8.0");
    create(scores);
    recognize(2ul);
    EXPECT_EQ(std::string(""), output());
}

// Blank has the better score, but "A" the better length-normalized score, so blank must not use up the limit
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, DefaultMaxExtensionsKeepBestHypothesis) {
    setParameter("*.max-beam-size", "1");
    setParameter("*.length-norm-scale", "1.0");
    create([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        return next == Blank ? (history.empty() ? 2.0 : 0.3) : (next == A and history.empty() ? 2.3 : unlikely);
    });
    recognize(1ul);
    EXPECT_EQ(std::string("A <b>"), labels());
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, BlankIsPossibleWithoutBeingInTheView) {
    create([](Labels const&, size_t, Nn::LabelIndex) -> Search::Score {
        return 1.0;
    });
    scorer_->viewCoversBlank = false;
    recognize(2ul);
    EXPECT_EQ(std::string("<b>"), labels());
    EXPECT_DOUBLE_EQ(2.0, score(), 1e-4);
}

// The first label scorer prefers "B" but doesn't score any transition, so this must not limit the labels
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, MaxExtensionsIgnoreUnscoredTransitions) {
    setParameter("*.max-extensions-per-hyp", "1");
    transitions_ = Nn::TransitionPresetType::NONE;
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score { return next == B ? 0.0 : 1.0; },
           Core::Ref<Nn::LabelScorer>(new TransducerScorer([](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
               if (history.empty()) {
                   return next == A ? 1.0 : (next == B ? 5.0 : unlikely);
               }
               return next == Blank ? 0.0 : unlikely;
           },
                                                           historyLength_)));
    recognize(1ul);
    EXPECT_EQ(std::string("A <b>"), labels());
}

// "", "A", "B" and "C" reach the end of the segment in different steps and with the same scoring context
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, LatticeContainsAllTerminatedHypotheses) {
    for (std::string mode : {"off", "viterbi", "sum"}) {
        for (size_t historyLength : {0ul, 100ul}) {
            historyLength_ = historyLength;
            setParameter("*.recombination-mode", mode);
            setParameter("*.max-labels-per-timeframe", "1");
            create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score {
                return next == Blank ? 1.0 : (next < SentenceEnd ? 2.0 : Core::Type<Search::Score>::max);
            });
            recognize(1ul);
            auto adaptor = Core::Ref<const Lattice::WordLatticeAdaptor>(dynamic_cast<Lattice::WordLatticeAdaptor const*>(search_->getCurrentBestWordLattice().get()));
            // Without recombination: one arc per token of "<b>", "A <b>", "B <b>" and "C <b>" and one to the final state for each.
            // With recombination, "A", "B" and "C" share the following <b>, and all hypotheses share the arc to the final state.
            size_t numArcs = mode == "viterbi" and historyLength == 0ul ? 6ul : 11ul;
            EXPECT_EQ(numArcs, size_t(Fsa::count(adaptor->get()->mainPart()).nArcs_));
        }
    }
}

// Labels end after the frame they were emitted in and the traceback ends with the segment
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, TracebackTimes) {
    create([](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        bool emit = frame == 1 and history.size() < 2;
        return next == Blank ? (emit ? unlikely : 0.0) : (emit and next == A ? 1.0 : unlikely);
    });
    recognize(4ul);
    EXPECT_EQ(std::string("<b> A A <b>"), labels());
    std::vector<size_t> times;
    auto                traceback = search_->getCurrentBestTraceback();
    for (auto const& item : *traceback) {
        if (item.pronunciation) {
            times.push_back(item.time);
        }
    }
    EXPECT_TRUE((times == std::vector<size_t>{1ul, 2ul, 2ul, 4ul}));
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, MaximumStableDelay) {
    // "A" and "B" stay equally likely, so without the pruning nothing gets stable
    ScoreFunction scores = [](Labels const& history, size_t, Nn::LabelIndex next) -> Search::Score {
        if (history.empty()) {
            return next == A ? 1.0 : (next == B ? 1.1 : unlikely);
        }
        return next == Blank ? 0.0 : unlikely;
    };
    setParameter("*.score-threshold", "50");
    for (bool enabled : {false, true}) {
        if (enabled) {
            setParameter("*.maximum-stable-delay", "3");
            setParameter("*.maximum-stable-delay-pruning-interval", "1");
        }
        create(scores);
        EXPECT_TRUE(search_->enterSegment().ok());
        for (size_t frame = 0ul; frame < 10ul; ++frame) {
            putFrame();
        }
        EXPECT_TRUE(search_->decodeManySteps().has_value());
        auto prefix = search_->getCommonPrefix();
        EXPECT_TRUE(prefix);
        EXPECT_EQ(enabled, prefix->time >= 7u);
        EXPECT_TRUE(search_->finishSegment().ok());
        EXPECT_EQ(std::string("A"), output());
    }
}

// "" has the better score but "A" the better length-normalized score, so only "A" may be kept
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, MaximumStableDelayWithLengthNormalization) {
    setParameter("*.length-norm-scale", "1.0");
    setParameter("*.maximum-stable-delay", "3");
    setParameter("*.maximum-stable-delay-pruning-interval", "1");
    create([](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        if (next == Blank) {
            return frame == 0 ? 2.0 : 0.0;
        }
        return next == A and history.empty() and frame == 0 ? 1.1 : unlikely;
    });
    recognize(10ul);
    EXPECT_EQ(std::string("A"), output());
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, SegmentWithoutFrames) {
    sentenceEndSpecial_ = "sentence-end";
    create([](Labels const&, size_t, Nn::LabelIndex) -> Search::Score {
        return 1.0;
    });
    recognize(0ul);
    EXPECT_EQ(std::string("</s>"), labels());
    recognize(1ul);
    EXPECT_EQ(std::string("<b> </s>"), labels());
}

// Nothing can follow after the first frame, so no hypothesis reaches the segment end
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, SentenceEndFallBackWithoutTerminatedHypothesis) {
    ScoreFunction scores = [](Labels const& history, size_t frame, Nn::LabelIndex next) -> Search::Score {
        return frame == 0 and (next == Blank or (next == A and history.empty())) ? (next == A ? -1.0 : 1.0) : Core::Type<Search::Score>::max;
    };
    create(scores);
    recognize(2ul);
    EXPECT_EQ(std::string("A <b>"), labels());

    setParameter("*.sentence-end-fall-back", "false");
    create(scores);
    recognize(2ul);
    EXPECT_EQ(std::string(""), labels());
    EXPECT_DOUBLE_EQ(0.0, score(), 1e-4);
    EXPECT_FALSE(search_->getCurrentBestWordLattice()->empty());
    // The next segment is not affected
    recognize(1ul);
    EXPECT_EQ(std::string("A <b>"), labels());
}

TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, SentenceEndFallBackWithImpossibleSentenceEnd) {
    sentenceEndSpecial_ = "sentence-end";
    setParameter("*.sentence-end-fall-back", "false");
    create([](Labels const&, size_t, Nn::LabelIndex next) -> Search::Score { return next == Blank ? 0.0 : unlikely; },
           [](Labels const&) {
               return Core::Type<Search::Score>::max;
           });
    recognize(1ul);
    EXPECT_EQ(std::string(""), labels());
}

// The label scorers have their own statistics channels, so they don't depend on the one of the search
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, LabelScorerStatisticsWithoutSearchStatistics) {
    create([](Labels const&, size_t, Nn::LabelIndex) -> Search::Score {
        return 1.0;
    });
    recognize(1ul);
    EXPECT_EQ(1ul, scorer_->numStatisticsLogged);
}

// Wrong configurations fail the segment instead of the whole process
TEST_F(Search, LexiconfreeRNNTAlignsyncBeamSearchTest, InvalidConfiguration) {
    ScoreFunction scores = [](Labels const&, size_t, Nn::LabelIndex) -> Search::Score {
        return 1.0;
    };
    blankSpecial_ = "";
    create(scores);
    EXPECT_FALSE(search_->enterSegment().ok());

    setParameter("*.blank-label-index", "5");  // not in the lexicon
    create(scores);
    EXPECT_FALSE(search_->enterSegment().ok());

    setParameter("*.blank-label-index", "0");
    create(scores);
    EXPECT_TRUE(search_->enterSegment().ok());

    setParameter("*.sentence-end-label-index", "0");  // same as blank
    create(scores);
    EXPECT_FALSE(search_->enterSegment().ok());

    setParameter("*.sentence-end-label-index", "4");
    setParameter("*.max-beam-size", "");
    create(scores);
    EXPECT_FALSE(search_->enterSegment().ok());
}
