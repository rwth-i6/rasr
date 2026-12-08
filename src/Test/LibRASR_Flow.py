"""
Tests for the Flow bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_Flow.py
"""

import unittest
import wave
from pathlib import Path

import librasr

DATA_DIR = Path(__file__).resolve().parent / "data" / "librispeech_single_segment"
FLOW_FILE = DATA_DIR / "feature.flow"
AUDIO_FILE = DATA_DIR / "8288-274162-0066.wav"


def make_data_source(end_time: str) -> librasr.FlowDataSource:
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("lib-rasr.file", str(FLOW_FILE))
    source = librasr.FlowDataSource(config, True)
    source.set_parameter("input-file", str(AUDIO_FILE))
    source.set_parameter("start-time", "0.0")
    source.set_parameter("end-time", end_time)
    source.set_parameter("track", "0")
    return source


class FlowTest(unittest.TestCase):
    def test_flow_value_types(self):
        timestamp = librasr.Timestamp(1.25, 2.5)
        self.assertTrue(timestamp.is_valid_timestamp())
        self.assertTrue(timestamp.contains(2.0))
        self.assertEqual(timestamp.start_time(), 1.25)
        self.assertEqual(timestamp.end_time(), 2.5)

        vector = librasr.FeatureVector(3)
        vector[0] = 1.0
        vector[1] = 2.0
        vector[2] = 3.0
        self.assertEqual(list(vector), [1.0, 2.0, 3.0])

        feature = librasr.MmFeature(1)
        feature.set(0, vector)
        self.assertEqual(feature.num_streams(), 1)
        self.assertEqual(list(feature.main_stream()), [1.0, 2.0, 3.0])

    def test_timestamp_operations(self):
        timestamp = librasr.Timestamp(1.0, 2.0)
        self.assertTrue(timestamp.contains(librasr.Timestamp(1.2, 1.8)))
        self.assertFalse(timestamp.contains(librasr.Timestamp(1.5, 2.5)))
        self.assertTrue(timestamp.overlap(librasr.Timestamp(1.5, 2.5)))
        self.assertFalse(timestamp.overlap(librasr.Timestamp(2.5, 3.0)))

        timestamp.expand_timestamp(librasr.Timestamp(0.5, 3.0))
        self.assertEqual((timestamp.start_time(), timestamp.end_time()), (0.5, 3.0))

        timestamp.set_start_time(0.25)
        timestamp.set_end_time(0.75)
        self.assertEqual((timestamp.get_start_time(), timestamp.get_end_time()), (0.25, 0.75))
        self.assertTrue(timestamp.equals_to_start_time(0.25))
        self.assertTrue(timestamp.equals_to_end_time(0.75))

        timestamp.invalidate_timestamp()
        self.assertFalse(timestamp.is_valid_timestamp())

    def test_feature_vector_bounds(self):
        vector = librasr.FeatureVector(2)
        self.assertEqual(len(vector), 2)
        with self.assertRaises(IndexError):
            vector[2]
        with self.assertRaises(IndexError):
            vector[2] = 1.0

    def test_mm_feature_streams(self):
        first = librasr.FeatureVector(1)
        first[0] = 1.0
        second = librasr.FeatureVector(2)
        second[0], second[1] = 2.0, 3.0

        feature = librasr.MmFeature(0)
        self.assertEqual(feature.add(first), 0)
        self.assertEqual(feature.add(second), 1)
        self.assertEqual(feature.num_streams(), 2)
        self.assertEqual(list(feature.main_stream()), [1.0])

        feature.set(0, second)
        self.assertEqual(list(feature.main_stream()), [2.0, 3.0])

    def test_feature_timestamp_is_a_snapshot(self):
        feature = librasr.Feature()
        feature.set_timestamp(librasr.Timestamp(1.0, 2.0))
        snapshot = feature.timestamp()
        snapshot.set_start_time(5.0)
        self.assertEqual(feature.timestamp().start_time(), 1.0)

    def test_main_stream_of_a_feature_is_not_writable_through_python(self):
        # Fails at d0bf57fe: main_stream hands out the frame's shared const vector.
        vector = librasr.FeatureVector(1)
        vector[0] = 1.0
        feature = librasr.MmFeature(1)
        feature.set(0, vector)
        stream = feature.main_stream()
        stream[0] = 123.0
        self.assertEqual(list(feature.main_stream()), [1.0])

    def test_flow_network_introspection(self):
        source = make_data_source("0.1")
        self.assertEqual(source.outputs(), [(0, "features")])
        self.assertEqual(source.output_name(0), "features")
        self.assertIsInstance(source.get_node("samples"), librasr.AbstractNode)

        source.configure()
        source.reset()
        source.configure_all()
        self.assertIsInstance(source.get_data(0), librasr.Data)

    def test_flow_data_source_yields_one_data_per_sample_then_none(self):
        with wave.open(str(AUDIO_FILE)) as audio:
            rate = audio.getframerate()
        source = make_data_source("0.1")
        source.configure_all()
        count = 0
        while source.get_data(0) is not None:
            count += 1
        self.assertEqual(count, round(0.1 * rate))

    def test_network_node_ownership(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set_selection("lib-rasr.test-network")
        network = librasr.Network(config, False)
        node = network.add_input_node(librasr.Configuration(config, "input"))
        self.assertIsInstance(node, librasr.InputNode)
        self.assertIs(network.get_node("input"), node)
        self.assertIsNone(network.add_input_node(librasr.Configuration(config, "input")))
        self.assertIsNone(network.get_node("does-not-exist"))
        del network
        # reference_internal keeps the network alive while the node is referenced
        self.assertEqual(node.get_eos(), node.get_eos())


if __name__ == "__main__":
    unittest.main()
