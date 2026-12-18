"""
Tests for the feature extractor bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_FeatureExtractor.py
"""

import gc
import os
import subprocess
import sys
import textwrap
import unittest
import wave
import weakref
from array import array
from pathlib import Path

import librasr

DATA_DIR = Path(__file__).resolve().parent / "data" / "librispeech_single_segment"
CORPUS_FILE = DATA_DIR / "corpus.xml.gz"
FLOW_FILE = DATA_DIR / "feature.flow"
MULTISTREAM_FLOW_FILE = DATA_DIR / "multistream.flow"  # port "features": two streams; port "doubled": the second alone
AUDIO_FILE = DATA_DIR / "8288-274162-0066.wav"
SAMPLE_SCALE = 3.0517578125e-05  # "scale" node in feature.flow, 1 / 2**15


def make_config(flow_file: Path = FLOW_FILE) -> librasr.Configuration:
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("corpus.file", str(CORPUS_FILE))
    config.set("corpus.audio-dir", str(DATA_DIR))
    config.set("corpus.allow-empty-whitelist", "true")
    config.set("feature-extractor.feature-extraction.file", str(flow_file))
    return config


def read_wav_samples():
    with wave.open(str(AUDIO_FILE)) as audio:
        assert audio.getsampwidth() == 2 and audio.getnchannels() == 1
        samples = array("h")
        samples.frombytes(audio.readframes(audio.getnframes()))
        return audio.getframerate(), samples


def run_corpus(visitor: librasr.SpeechCorpusVisitor) -> None:
    config = make_config()
    config.set_selection("lib-rasr.corpus")
    librasr.CorpusDescription(config).accept(visitor)


class CollectingFeatureExtractor(librasr.FeatureExtractor):
    """Copy every feature value and timestamp out of the callback."""

    def __init__(self, config):
        super().__init__(config)
        self.descriptions = 0
        self.values = []
        self.timestamps = []

    def set_feature_description(self, description):
        self.descriptions += 1

    def process_feature(self, feature):
        self.values.append(list(feature.main_stream()))
        timestamp = feature.timestamp()
        self.timestamps.append((timestamp.start_time(), timestamp.end_time()))


class FeatureExtractorTest(unittest.TestCase):
    def extract(self, extractor_class=CollectingFeatureExtractor, flow_file=FLOW_FILE):
        config = make_config(flow_file)
        config.set_selection("lib-rasr.feature-extractor")
        extractor = extractor_class(config)
        visitor = librasr.SpeechCorpusVisitor(make_config())
        extractor.sign_on(visitor)
        run_corpus(visitor)
        return extractor

    def test_feature_extractor_callbacks(self):
        """FeatureExtractor's protected virtual callbacks reach Python overrides."""

        class Extractor(librasr.FeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.description_num_streams = None
                self.num_features = 0
                self.first_feature_size = None
                self.first_timestamp = None

            def set_feature_description(self, description):
                assert isinstance(description, librasr.FeatureDescription)
                assert description.verify_number_of_streams(1)
                self.description_num_streams = description.num_streams()

            def process_feature(self, feature):
                assert isinstance(feature, librasr.Feature)
                assert feature.num_streams() == 1
                if self.num_features == 0:
                    stream = feature.main_stream()
                    timestamp = feature.timestamp()
                    assert isinstance(stream, librasr.FeatureVector)
                    assert isinstance(timestamp, librasr.Timestamp)
                    self.first_feature_size = len(stream)
                    self.first_timestamp = (timestamp.start_time(), timestamp.end_time())
                self.num_features += 1

        extractor = self.extract(Extractor)
        self.assertEqual(extractor.description_num_streams, 1)
        self.assertGreater(extractor.num_features, 0)
        self.assertGreater(extractor.first_feature_size, 0)
        self.assertLessEqual(extractor.first_timestamp[0], extractor.first_timestamp[1])

    def test_features_equal_scaled_wav_samples(self):
        rate, samples = read_wav_samples()
        extractor = self.extract()
        self.assertEqual(extractor.descriptions, 1)
        self.assertEqual(len(extractor.values), len(samples))
        self.assertTrue(all(len(v) == 1 for v in extractor.values))
        for index in (0, 1, 1000, len(samples) // 2, len(samples) - 1):
            self.assertAlmostEqual(extractor.values[index][0], samples[index] * SAMPLE_SCALE, places=7)

        for index in (0, 1, 1000, len(samples) - 1):
            self.assertAlmostEqual(extractor.timestamps[index][0], index / rate, places=6)
        starts = [start for start, _ in extractor.timestamps]
        self.assertEqual(starts, sorted(starts))

    def test_kept_features_stay_valid_after_extraction(self):
        kept = []

        class Keeping(librasr.FeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.snapshots = []

            def process_feature(self, feature):
                if len(kept) < 100:
                    kept.append(feature)
                    self.snapshots.append(list(feature.main_stream()))

        extractor = self.extract(Keeping)
        self.assertEqual([list(f.main_stream()) for f in kept], extractor.snapshots)

    def test_process_segment_override(self):
        class Overriding(CollectingFeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.segment_names = []

            def process_segment(self, segment):
                self.segment_names.append(segment.name())
                super().process_segment(segment)

        extractor = self.extract(Overriding)
        self.assertEqual(extractor.segment_names, ["8288-274162-0066"])
        self.assertGreater(len(extractor.values), 0)

    def test_exception_in_callback_propagates_and_extractor_is_reusable(self):
        class Raising(librasr.FeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.count = 0
                self.raise_at = 3

            def process_feature(self, feature):
                self.count += 1
                if self.count == self.raise_at:
                    raise ValueError("stop")

        config = make_config()
        config.set_selection("lib-rasr.feature-extractor")
        extractor = Raising(config)
        visitor = librasr.SpeechCorpusVisitor(make_config())
        extractor.sign_on(visitor)
        with self.assertRaisesRegex(ValueError, "stop"):
            run_corpus(visitor)
        self.assertEqual(extractor.count, 3)

        extractor.count = 0
        extractor.raise_at = -1
        run_corpus(visitor)
        _, samples = read_wav_samples()
        self.assertEqual(extractor.count, len(samples))  # the whole segment again, nothing left over from the first run

    def test_no_load_from_file_argument(self):
        # Ended the process at 5619ced9: with load_from_file=False, the empty network has no main output.
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor")
        with self.assertRaises(TypeError):
            librasr.FeatureExtractor(config, False)
        config.set_selection("lib-rasr.feature-extractor.feature-extraction")
        with self.assertRaises(TypeError):
            librasr.DataSource(config, False)

    def test_data_source_get_feature_ends_with_eos(self):
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor.feature-extraction")
        source = librasr.DataSource(config)
        source.set_parameter("input-file", str(AUDIO_FILE))
        source.set_parameter("start-time", "0.0")
        source.set_parameter("end-time", "0.01")
        source.set_parameter("track", "0")
        source.configure_all()
        rate, samples = read_wav_samples()
        features = []
        while feature := source.get_feature():
            self.assertIsInstance(feature, librasr.Feature)
            features.append(feature)
        self.assertTrue(feature.is_eos())
        self.assertEqual(len(features), round(0.01 * rate))
        self.assertAlmostEqual(list(features[1].main_stream())[0], samples[1] * SAMPLE_SCALE, places=7)

    def test_failed_node_raises_runtime_error_when_errors_are_ignored(self):
        # As get_data's docstring says. A fresh interpreter, because the default on-error ends the process.
        code = f"""
            import sys
            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            import librasr
            from LibRASR_FeatureExtractor import make_config

            config = make_config()
            config.set("*.on-error", "ignore")
            config.set("*.on-critical-error", "ignore")
            config.set_selection("lib-rasr.feature-extractor.feature-extraction")
            source = librasr.DataSource(config)
            source.set_parameter("input-file", {str(DATA_DIR / "does-not-exist.wav")!r})
            source.set_parameter("start-time", "0.0")
            source.set_parameter("end-time", "0.01")
            source.set_parameter("track", "0")
            source.configure_all()
            try:
                source.get_data()
            except RuntimeError:
                print("raised")
            """
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            timeout=120,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        )
        self.assertEqual(result.returncode, 0, result.stdout[-500:] + result.stderr[-500:])
        self.assertIn("raised", result.stdout.splitlines())

    def test_all_corpus_callbacks_reach_python_overrides(self):
        """Every overridable callback is forwarded, in the order the visitor calls them (not only the feature ones)."""
        calls = []

        class Tracing(librasr.FeatureExtractor):
            def enter_corpus(self, corpus):
                calls.append("enter_corpus")
                super().enter_corpus(corpus)

            def leave_corpus(self, corpus):
                calls.append("leave_corpus")
                super().leave_corpus(corpus)

            def enter_recording(self, recording):
                calls.append("enter_recording")
                super().enter_recording(recording)

            def leave_recording(self, recording):
                calls.append("leave_recording")
                super().leave_recording(recording)

            def enter_speech_segment(self, segment):
                calls.append("enter_speech_segment")
                super().enter_speech_segment(segment)  # calls enter_segment

            def enter_segment(self, segment):
                calls.append("enter_segment")
                super().enter_segment(segment)  # initializes the network

            def process_speech_segment(self, segment):
                calls.append("process_speech_segment")
                super().process_speech_segment(segment)  # calls process_segment

            def process_segment(self, segment):
                calls.append("process_segment")
                super().process_segment(segment)

            def set_feature_description(self, description):
                calls.append("set_feature_description")

            def process_feature(self, feature):
                if calls[-1] != "process_feature":
                    calls.append("process_feature")

            def leave_speech_segment(self, segment):
                calls.append("leave_speech_segment")
                super().leave_speech_segment(segment)  # calls leave_segment

            def leave_segment(self, segment):
                calls.append("leave_segment")
                super().leave_segment(segment)

        self.extract(Tracing)
        self.assertEqual(
            calls,
            [
                "enter_corpus",
                "enter_recording",
                "enter_speech_segment",
                "enter_segment",
                "process_speech_segment",
                "process_segment",
                "set_feature_description",
                "process_feature",
                "leave_speech_segment",
                "leave_segment",
                "leave_recording",
                "leave_corpus",
            ],
        )

    def test_data_extractor_is_not_bound(self):
        # FeatureExtractor covers it; see the comment in FeatureExtractor.cc
        self.assertFalse(hasattr(librasr, "DataExtractor"))
        self.assertTrue(issubclass(librasr.FeatureExtractor, librasr.CorpusProcessor))

    def test_extractor_outlives_python_reference_while_signed_on(self):
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor")
        counts = []

        class Counting(librasr.FeatureExtractor):
            def process_feature(self, feature):
                counts.append(1)

        visitor = librasr.SpeechCorpusVisitor(make_config())
        Counting(config).sign_on(visitor)  # only the visitor keeps it alive
        run_corpus(visitor)
        self.assertGreater(len(counts), 0)


    def test_aggregate_port_gives_one_stream_per_aggregated_vector(self):
        rate, samples = read_wav_samples()

        class Streams(librasr.FeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.streams = []

            def process_feature(self, feature):
                self.streams.append([list(stream) for stream in feature])

        extractor = self.extract(Streams, MULTISTREAM_FLOW_FILE)
        self.assertEqual(len(extractor.streams), len(samples))
        for index in (0, 1000, len(samples) - 1):
            scaled, doubled = extractor.streams[index]
            self.assertAlmostEqual(scaled[0], samples[index] * SAMPLE_SCALE, places=7)
            self.assertEqual(doubled[0], 2 * scaled[0])

    def test_data_source_get_data_returns_the_aggregate(self):
        config = make_config(MULTISTREAM_FLOW_FILE)
        config.set_selection("lib-rasr.feature-extractor.feature-extraction")
        source = librasr.DataSource(config)
        for key, value in (("input-file", str(AUDIO_FILE)), ("start-time", "0.0"), ("end-time", "0.01"), ("track", "0")):
            source.set_parameter(key, value)
        source.configure_all()
        aggregate = source.get_data(source.get_output("features"))
        self.assertIsInstance(aggregate, librasr.AggregateVectorF32)
        self.assertEqual(len(aggregate), 2)
        scaled, doubled = (vector.to_list() for vector in aggregate)
        self.assertEqual(doubled, [2 * value for value in scaled])
        feature = librasr.Feature(aggregate)
        self.assertEqual(feature.num_streams(), 2)
        self.assertEqual(list(feature[1]), doubled)

    def test_process_segment_pulls_a_second_port_through_data_source(self):
        class TwoPorts(librasr.FeatureExtractor):
            def __init__(self, config):
                super().__init__(config)
                self.main = []
                self.doubled = []

            def process_feature(self, feature):
                self.main.append(feature[0][0])

            def process_segment(self, segment):
                super().process_segment(segment)  # pulls the main port, "features"
                source = self.data_source()
                port = source.get_output("doubled")
                while feature := source.get_feature(port):
                    self.doubled.append(feature.main_stream()[0])
                self.last = feature

        extractor = self.extract(TwoPorts, MULTISTREAM_FLOW_FILE)
        self.assertTrue(extractor.last.is_eos())
        self.assertGreater(len(extractor.main), 0)
        self.assertEqual(extractor.doubled, [2 * value for value in extractor.main])

    def test_data_source_outlives_python_reference_only_with_the_extractor(self):
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor")
        extractor = CollectingFeatureExtractor(config)
        source = extractor.data_source()
        self.assertIsInstance(source, librasr.DataSource)
        extractor_ref = weakref.ref(extractor)
        del extractor
        gc.collect()
        self.assertIsNotNone(extractor_ref())  # reference_internal keeps the extractor alive while the source is referenced
        self.assertEqual(source.output_name(source.get_output("features")), "features")
        del source
        gc.collect()
        self.assertIsNone(extractor_ref())

if __name__ == "__main__":
    unittest.main()
