"""
Tests for the feature extractor bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_FeatureExtractor.py
"""

import unittest
import wave
from array import array
from pathlib import Path

import librasr

DATA_DIR = Path(__file__).resolve().parent / "data" / "librispeech_single_segment"
CORPUS_FILE = DATA_DIR / "corpus.xml.gz"
FLOW_FILE = DATA_DIR / "feature.flow"
AUDIO_FILE = DATA_DIR / "8288-274162-0066.wav"
SAMPLE_SCALE = 3.0517578125e-05  # "scale" node in feature.flow, 1 / 2**15


def make_config() -> librasr.Configuration:
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("lib-rasr.corpus.file", str(CORPUS_FILE))
    config.set("lib-rasr.corpus.audio-dir", str(DATA_DIR))
    config.set("lib-rasr.corpus.allow-empty-whitelist", "true")
    config.set("lib-rasr.feature-extractor.feature-extraction.file", str(FLOW_FILE))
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
        super().__init__(config, True)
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
    def extract(self, extractor_class=CollectingFeatureExtractor):
        config = make_config()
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
                super().__init__(config, True)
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
                super().__init__(config, True)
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
                super().__init__(config, True)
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
        self.assertGreater(extractor.count, 3)

    def test_data_source_get_feature_ends_with_eos(self):
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor.feature-extraction")
        source = librasr.DataSource(config, True)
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

    def test_data_extractor_cannot_be_instantiated(self):
        # DataExtractor has no trampoline: a Python subclass would be silently ignored by C++.
        with self.assertRaises(TypeError):
            librasr.DataExtractor(make_config(), True)

    def test_extractor_outlives_python_reference_while_signed_on(self):
        config = make_config()
        config.set_selection("lib-rasr.feature-extractor")
        counts = []

        class Counting(librasr.FeatureExtractor):
            def process_feature(self, feature):
                counts.append(1)

        visitor = librasr.SpeechCorpusVisitor(make_config())
        Counting(config, True).sign_on(visitor)  # only the visitor keeps it alive
        run_corpus(visitor)
        self.assertGreater(len(counts), 0)


if __name__ == "__main__":
    unittest.main()
