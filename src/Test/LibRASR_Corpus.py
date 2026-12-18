"""
Tests for the corpus bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_Corpus.py
"""

import gc
import os
import subprocess
import sys
import textwrap
import unittest
import weakref
from pathlib import Path

import librasr

DATA_DIR = Path(__file__).resolve().parent / "data" / "librispeech_single_segment"
CORPUS_FILE = DATA_DIR / "corpus.xml.gz"
FLOW_FILE = DATA_DIR / "feature.flow"
SEGMENT_NAME = "8288-274162-0066"


def make_config() -> librasr.Configuration:
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("corpus.file", str(CORPUS_FILE))
    config.set("corpus.audio-dir", str(DATA_DIR))
    config.set("corpus.allow-empty-whitelist", "true")
    config.set("feature-extractor.feature-extraction.file", str(FLOW_FILE))
    return config


def run_corpus(visitor: librasr.SpeechCorpusVisitor) -> librasr.CorpusDescription:
    config = make_config()
    config.set_selection("lib-rasr.corpus")
    corpus = librasr.CorpusDescription(config)
    corpus.accept(visitor)
    return corpus


def run_isolated(code: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter, so a crash fails one test instead of the whole run."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
    )


class OrderTrackingVisitor(librasr.SpeechCorpusVisitor):
    """Record every callback, and forward to the C++ implementation so signed-on processors run."""

    def __init__(self, config):
        super().__init__(config)
        self.events = []

    def enter_corpus(self, corpus):
        self.events.append(("enter_corpus", corpus.name()))
        super().enter_corpus(corpus)

    def leave_corpus(self, corpus):
        self.events.append(("leave_corpus", corpus.name()))
        super().leave_corpus(corpus)

    def enter_recording(self, recording):
        self.events.append(("enter_recording", recording.name()))
        super().enter_recording(recording)

    def leave_recording(self, recording):
        self.events.append(("leave_recording", recording.name()))
        super().leave_recording(recording)

    def visit_speech_segment(self, segment):
        self.events.append(("visit_speech_segment", segment.name()))
        super().visit_speech_segment(segment)


class CountingFeatureExtractor(librasr.FeatureExtractor):
    """Count the features a signed-on extractor receives."""

    def __init__(self, config):
        super().__init__(config)
        self.num_features = 0

    def process_feature(self, feature):
        self.num_features += 1


def make_feature_extractor() -> CountingFeatureExtractor:
    config = make_config()
    config.set_selection("lib-rasr.feature-extractor")
    return CountingFeatureExtractor(config)


class CorpusTest(unittest.TestCase):
    def test_snake_case_corpus_callbacks(self):
        """C++ corpus traversal reaches snake_case Python overrides."""
        corpora, recordings, segments = [], [], []

        class Visitor(librasr.SpeechCorpusVisitor):
            def enter_corpus(self, corpus):
                assert isinstance(corpus, librasr.Corpus)
                corpora.append(corpus.name())

            def enter_recording(self, recording):
                assert isinstance(recording, librasr.Recording)
                recordings.append((recording.name(), recording.audio()))

            def visit_speech_segment(self, segment):
                assert isinstance(segment, librasr.SpeechSegment)
                segments.append((segment.name(), segment.orth(), segment.start(), segment.end()))

        run_corpus(Visitor(make_config()))

        self.assertEqual(corpora, ["dev-other"])
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings[0][0], SEGMENT_NAME)
        self.assertTrue(recordings[0][1].endswith(f"{SEGMENT_NAME}.wav"))
        self.assertEqual(len(segments), 1)
        name, orth, start, end = segments[0]
        self.assertEqual(name, SEGMENT_NAME)
        self.assertIn("SHE SAID", orth)
        self.assertEqual(start, 0.0)
        self.assertGreater(end, 0.0)

    def test_entities_built_from_python(self):
        corpus = librasr.Corpus(None)
        corpus.set_name("c")
        recording = librasr.Recording(corpus)
        recording.set_name("r")
        recording.set_audio("/x/r.wav")
        recording.set_duration(2.5)
        segment = librasr.SpeechSegment(recording)
        segment.set_name("s")
        segment.set_start(0.5)
        segment.set_end(1.5)
        segment.set_orth("HELLO WORLD ")  # RASR's normalized form: single blanks, one trailing blank

        self.assertEqual(recording.audio(), "/x/r.wav")
        self.assertEqual(recording.duration(), 2.5)
        self.assertIs(segment.recording(), recording)
        self.assertEqual(segment.type(), librasr.Segment.Type.type_speech)
        self.assertEqual((segment.start(), segment.end()), (0.5, 1.5))
        self.assertEqual(segment.orth(), "HELLO WORLD ")
        self.assertEqual(segment.full_name(), "c/r/s")
        self.assertEqual(recording.level(), 1)
        self.assertEqual(corpus.level(), 0)

    def test_invalid_entity_arguments_raise(self):
        corpus = librasr.Corpus(None)
        for name in ("a/", "/a", "ANONYMOUS"):
            with self.assertRaises(ValueError, msg=name):
                corpus.set_name(name)
        corpus.reserve_name("r")
        with self.assertRaises(ValueError):
            corpus.reserve_name("r")
        with self.assertRaises(TypeError):
            librasr.Recording(None)
        with self.assertRaises(TypeError):
            librasr.Segment(librasr.Segment.Type.type_speech, None)
        with self.assertRaises(TypeError):
            librasr.SpeechSegment(None)

    def test_set_orth_accepts_unnormalized_text(self):
        # Aborted the interpreter at d0bf57fe: the setters required pre-normalized whitespace.
        result = run_isolated(
            """
            import librasr
            corpus = librasr.Corpus(None)
            segment = librasr.SpeechSegment(librasr.Recording(corpus))
            segment.set_orth("HELLO  WORLD")
            assert segment.orth() == "HELLO WORLD ", repr(segment.orth())
            segment.set_left_context_orth(" BEFORE")
            assert segment.left_context_orth() == "BEFORE ", repr(segment.left_context_orth())
            segment.set_right_context_orth("AFTER\tTHAT")
            assert segment.right_context_orth() == "AFTER THAT ", repr(segment.right_context_orth())
            print("ok")
            """
        )
        self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])

    def test_parsed_corpus_contents(self):
        seen = {}

        class Visitor(librasr.SpeechCorpusVisitor):
            # enter_corpus fires on <corpus> before its <speaker-description> children are parsed,
            # so look speakers up once the corpus is complete.
            def leave_corpus(self, corpus):
                speaker = corpus.speaker("8288")
                seen["corpus_speaker"] = (speaker.name(), speaker.gender())
                seen["missing_speaker"] = corpus.speaker("does-not-exist")

            def enter_recording(self, recording):
                seen["recording_full_name"] = recording.full_name()
                speaker = recording.speaker("8288")  # defined on the corpus, found via the parent
                seen["recording_speaker"] = speaker.name() if speaker else None

            def visit_speech_segment(self, segment):
                speaker = segment.speaker()
                seen["segment_speaker"] = (speaker.name(), speaker.gender())
                seen["segment_full_name"] = segment.full_name()
                seen["segment_end"] = segment.end()
                seen["segment_type"] = segment.type()

        corpus = run_corpus(Visitor(make_config()))

        male = librasr.Speaker.Gender.male
        self.assertEqual(seen["corpus_speaker"], ("8288", male))
        self.assertIsNone(seen["missing_speaker"])
        self.assertEqual(seen["recording_full_name"], f"dev-other/{SEGMENT_NAME}")
        self.assertEqual(seen["recording_speaker"], "8288")
        self.assertEqual(seen["segment_full_name"], f"dev-other/{SEGMENT_NAME}/{SEGMENT_NAME}")
        self.assertEqual(seen["segment_speaker"], ("8288", male))
        self.assertAlmostEqual(seen["segment_end"], 7.065)
        self.assertEqual(seen["segment_type"], librasr.Segment.Type.type_speech)
        self.assertEqual(corpus.total_segment_count(), 1)

    def test_string_expression(self):
        expression = librasr.StringExpression("$(corpus)/$(segment)")
        self.assertFalse(expression.is_constant())
        self.assertTrue(expression.has_variable("segment"))
        self.assertIsNone(expression.value())  # variables without a value
        self.assertEqual(expression.value(ignore_unknown_parameters=True), "$(corpus)/$(segment)")
        expression.set_variable("corpus", "dev-other")
        expression.set_variable("segment", "1")
        self.assertEqual(expression.value(), "dev-other/1")
        self.assertEqual(librasr.StringExpression().value(), "")
        tagged = librasr.StringExpression("<corpus-0>_<speaker>", "<", ">")
        self.assertTrue(tagged.has_variable("speaker"))
        with self.assertRaises(ValueError):
            librasr.StringExpression("$(unclosed")

    def test_corpus_key(self):
        config = make_config()
        config.set("corpus-key.template", "<corpus-0>_<speaker>")
        key = librasr.CorpusKey(librasr.Configuration(config, "corpus-key"))
        keys = []

        # the visitor sets the key's variables for the processors' segment callbacks and clears them afterwards
        class Processor(librasr.CorpusProcessor):
            def process_speech_segment(self, segment):
                keys.append(key.resolve())

        visitor = librasr.SpeechCorpusVisitor(make_config())
        visitor.sign_on(key)
        Processor(make_config()).sign_on(visitor)
        run_corpus(visitor)
        self.assertEqual(keys, ["dev-other_8288"])
        with self.assertRaises(ValueError):
            key.resolve()  # cleared after the segment

    def test_corpus_key_errors_raise(self):
        with self.assertRaises(ValueError):
            librasr.CorpusKey(make_config())  # no template
        config = make_config()
        config.set("corpus-key.template", "<speaker>")
        key = librasr.CorpusKey(librasr.Configuration(config, "corpus-key"))
        with self.assertRaises(ValueError):
            key.resolve()  # outside a traversal

    def test_callback_order(self):
        visitor = OrderTrackingVisitor(make_config())
        run_corpus(visitor)
        self.assertEqual(
            visitor.events,
            [
                ("enter_corpus", "dev-other"),
                ("enter_recording", SEGMENT_NAME),
                ("visit_speech_segment", SEGMENT_NAME),
                ("leave_recording", SEGMENT_NAME),
                ("leave_corpus", "dev-other"),
            ],
        )

    def test_callback_order_with_segment_order(self):
        config = make_config()
        config.set("corpus.segment-order-shuffle", "true")
        config.set_selection("lib-rasr.corpus")
        visitor = OrderTrackingVisitor(make_config())
        librasr.CorpusDescription(config).accept(visitor)
        self.assertEqual(
            visitor.events,
            [
                ("enter_corpus", "dev-other"),
                ("enter_recording", SEGMENT_NAME),
                ("visit_speech_segment", SEGMENT_NAME),
                ("leave_recording", SEGMENT_NAME),
                ("leave_corpus", "dev-other"),
            ],
        )

    def test_exception_in_leave_callback_with_segment_order_raises(self):
        # Aborted the interpreter at 5bb1044d: with segment ordering, the final leave calls ran in a destructor.
        for callback in ("leave_recording", "leave_corpus"):
            with self.subTest(callback=callback):
                result = run_isolated(
                    f"""
                    import sys
                    sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
                    import librasr
                    from LibRASR_Corpus import make_config

                    class Raising(librasr.SpeechCorpusVisitor):
                        def {callback}(self, entity):
                            raise ValueError("raised in {callback}")

                    config = make_config()
                    config.set("corpus.segment-order-shuffle", "true")
                    config.set_selection("lib-rasr.corpus")
                    corpus = librasr.CorpusDescription(config)
                    try:
                        corpus.accept(Raising(make_config()))
                    except ValueError as e:
                        print(e)
                    """
                )
                self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])
                self.assertIn(f"raised in {callback}", result.stdout.splitlines())  # RASR also logs to stdout

    def test_python_override_that_calls_super_still_drives_processors(self):
        extractor = make_feature_extractor()
        visitor = OrderTrackingVisitor(make_config())
        extractor.sign_on(visitor)
        run_corpus(visitor)
        self.assertGreater(extractor.num_features, 0)

    def test_python_override_without_super_bypasses_processors(self):
        class Silent(librasr.SpeechCorpusVisitor):
            def visit_speech_segment(self, segment):
                pass

        extractor = make_feature_extractor()
        visitor = Silent(make_config())
        extractor.sign_on(visitor)
        run_corpus(visitor)
        self.assertEqual(extractor.num_features, 0)

    def test_python_corpus_processor_overrides_are_called(self):
        # Failed at d0bf57fe: CorpusProcessor had no trampoline, so the overrides were ignored.
        calls = []

        class Processor(librasr.CorpusProcessor):
            def enter_corpus(self, corpus):
                calls.append("enter_corpus")

            def process_speech_segment(self, segment):
                calls.append("process_speech_segment")

        config = make_config()
        visitor = librasr.SpeechCorpusVisitor(config)
        processor = Processor(config)
        processor.sign_on(visitor)
        run_corpus(visitor)
        self.assertEqual(calls, ["enter_corpus", "process_speech_segment"])

    def test_visitor_sign_on_extractor_signs_on_its_data_source(self):
        # Failed at d47456d6: visitor.sign_on(extractor) signed on only the processor, so its network got no input.
        result = run_isolated(
            f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            from LibRASR_Corpus import OrderTrackingVisitor, make_config, make_feature_extractor, run_corpus

            extractor = make_feature_extractor()
            visitor = OrderTrackingVisitor(make_config())
            visitor.sign_on(extractor)
            run_corpus(visitor)
            print("features", extractor.num_features)
            """
        )
        self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])
        counts = [int(line.split()[1]) for line in result.stdout.splitlines() if line.startswith("features ")]
        self.assertEqual(len(counts), 1, result.stdout[-500:])
        self.assertGreater(counts[0], 0)

    def test_sign_on_none_raises(self):
        visitor = librasr.SpeechCorpusVisitor(make_config())
        with self.assertRaises(TypeError):
            visitor.sign_on(None)

    def test_signing_on_twice_raises(self):
        # Aborted the interpreter at d47456d6: Speech::CorpusVisitor::signOn requires that nothing is signed on twice.
        result = run_isolated(
            f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            import librasr
            from LibRASR_Corpus import make_config, make_feature_extractor

            failed = []

            def expect_value_error(label, sign_on):
                try:
                    sign_on()
                except ValueError:
                    return
                failed.append(label)

            config = make_config()
            processor = librasr.CorpusProcessor(config)
            visitor = librasr.SpeechCorpusVisitor(config)
            visitor.sign_on(processor)
            expect_value_error("visitor.sign_on(processor) twice", lambda: visitor.sign_on(processor))
            expect_value_error("processor.sign_on(visitor) after visitor.sign_on", lambda: processor.sign_on(visitor))

            extractor = make_feature_extractor()
            visitor = librasr.SpeechCorpusVisitor(config)
            extractor.sign_on(visitor)
            expect_value_error("extractor.sign_on(visitor) twice", lambda: extractor.sign_on(visitor))
            expect_value_error("visitor.sign_on(extractor) after extractor.sign_on", lambda: visitor.sign_on(extractor))
            expect_value_error("visitor.sign_on(its data source)", lambda: visitor.sign_on(extractor.data_source()))

            extractor = make_feature_extractor()
            visitor = librasr.SpeechCorpusVisitor(config)
            visitor.sign_on(extractor.data_source())
            expect_value_error("extractor.sign_on after its data source", lambda: extractor.sign_on(visitor))

            key_config = make_config()
            key_config.set("corpus-key.template", "<speaker>")
            key = librasr.CorpusKey(librasr.Configuration(key_config, "corpus-key"))
            visitor.sign_on(key)
            expect_value_error("visitor.sign_on(corpus_key) twice", lambda: visitor.sign_on(key))

            print("failed:", failed)
            """
        )
        self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])
        self.assertIn("failed: []", result.stdout.splitlines(), result.stdout[-500:])

    def test_accept_does_not_keep_the_visitor_alive(self):
        # the traversal runs inside accept(): the description must not hold the visitor afterwards
        config = make_config()
        config.set_selection("lib-rasr.corpus")
        corpus = librasr.CorpusDescription(config)
        visitor = OrderTrackingVisitor(make_config())
        visitor_ref = weakref.ref(visitor)
        corpus.accept(visitor)
        corpus.accept(visitor)
        self.assertEqual(len(visitor.events), 10)  # both traversals reached the visitor
        del visitor
        gc.collect()
        self.assertIsNone(visitor_ref())
        second = OrderTrackingVisitor(make_config())
        corpus.accept(second)  # the description still works with a new visitor
        self.assertEqual(len(second.events), 5)


if __name__ == "__main__":
    unittest.main()
