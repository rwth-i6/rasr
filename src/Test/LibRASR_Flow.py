"""
Tests for the Flow bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_Flow.py
"""

import gc
import unittest
import wave
import weakref
from array import array
from pathlib import Path

import numpy as np

import librasr

DATA_DIR = Path(__file__).resolve().parent / "data" / "librispeech_single_segment"
FLOW_FILE = DATA_DIR / "feature.flow"
AUDIO_FILE = DATA_DIR / "8288-274162-0066.wav"
SAMPLE_SCALE = 3.0517578125e-05  # "scale" node in feature.flow, 1 / 2**15


def make_data_source(end_time: str) -> librasr.FlowDataSource:
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("file", str(FLOW_FILE))
    source = librasr.FlowDataSource(config, True)
    source.set_parameter("input-file", str(AUDIO_FILE))
    source.set_parameter("start-time", "0.0")
    source.set_parameter("end-time", end_time)
    source.set_parameter("track", "0")
    return source


MULTIPLY_NETWORK = """
<network name="network">
  <in name="in"/>
  <out name="out"/>
  <node name="multiply" filter="generic-vector-f32-multiplication" value="2.0"/>
  <link from="network:in" to="multiply"/>
  <link from="multiply" to="network:out"/>
</network>
"""

STREAM_NETWORK = """
<network name="network">
  <out name="out"/>
  <node name="input" filter="stream-input" sample-type="s16" sample-rate="16000" block-size="4"/>
  <link from="input" to="network:out"/>
</network>
"""


def make_multiply_network():
    """A network fed from Python: one VectorF32 input, multiplied by 2."""
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    network = librasr.Network(config, False)
    network.build_from_string(MULTIPLY_NETWORK)
    port_in, port_out = network.get_input("in"), network.get_output("out")
    attributes = librasr.Attributes()
    attributes.set("datatype", librasr.VectorF32.datatype_name)
    network.put_attributes(port_in, attributes)
    network.configure()
    return network, port_in, port_out


class FlowTest(unittest.TestCase):
    def test_flow_value_types(self):
        timestamp = librasr.Timestamp(1.25, 2.5)
        self.assertTrue(timestamp.is_valid_timestamp())
        self.assertTrue(timestamp.contains(2.0))
        self.assertEqual(timestamp.start_time(), 1.25)
        self.assertEqual(timestamp.end_time(), 2.5)

        vector = librasr.FeatureVector([1.0, 2.0, 3.0])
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
        vector = librasr.FeatureVector([1.0, 2.0])
        self.assertEqual(len(vector), 2)
        with self.assertRaises(IndexError):
            vector[2]

    def test_mm_feature_streams(self):
        first = librasr.FeatureVector([1.0])
        second = librasr.FeatureVector([2.0, 3.0])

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

    def test_feature_vectors_are_read_only(self):
        # Mm::Feature holds its streams as TsRef<const Vector> and may share them; Python must not write into them.
        vector = librasr.FeatureVector([1.0, 2.0])
        feature = librasr.MmFeature(2)
        feature.set([0, 1], vector)  # one vector shared by two streams
        stream = feature.main_stream()
        with self.assertRaises(TypeError):
            stream[0] = 123.0
        view = np.asarray(stream)
        self.assertEqual(view.dtype, np.float32)
        self.assertFalse(view.flags.writeable)
        with self.assertRaises(ValueError):
            view[0] = 123.0
        self.assertTrue(np.shares_memory(view, np.asarray(vector)))  # zero-copy
        self.assertEqual(vector.to_list(), [1.0, 2.0])
        self.assertEqual(list(feature.main_stream()), [1.0, 2.0])

    def test_flow_network_introspection(self):
        source = make_data_source("0.1")
        self.assertEqual(source.outputs(), [(0, "features")])
        self.assertEqual(source.output_name(0), "features")
        self.assertIsInstance(source.get_node("samples"), librasr.AbstractNode)

        source.configure()
        source.reset()
        source.configure_all()
        self.assertIsInstance(source.get_data(0), librasr.Data)

    def test_flow_data_source_yields_one_data_per_sample_then_eos(self):
        with wave.open(str(AUDIO_FILE)) as audio:
            rate = audio.getframerate()
        source = make_data_source("0.1")
        source.configure_all()
        count = 0
        while data := source.get_data(0):
            count += 1
        self.assertTrue(data.is_eos())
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
        network_ref = weakref.ref(network)
        del network
        gc.collect()
        # reference_internal keeps the network alive while the node is referenced
        self.assertIsNotNone(network_ref())
        del node
        gc.collect()
        self.assertIsNone(network_ref())


    def test_stream_input_reads_from_the_byte_stream_appender(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        network = librasr.Network(config, False)
        network.build_from_string(STREAM_NETWORK)
        node = network.get_node("input")
        self.assertIsInstance(node, librasr.InputNode)
        chunks = [np.array([1, 2, 3, 4, 5, 6], dtype=np.int16)]
        queue_sizes = []

        def append(queue):
            queue_sizes.append(len(queue))
            if chunks:
                queue.append(chunks.pop(0))
            else:
                node.set_eos(True)

        node.set_byte_stream_appender(append)
        node.set_eos(False)  # the node starts at end of stream
        network.configure()
        port = network.get_output("out")
        first, second, end = network.get_data(port), network.get_data(port), network.get_data(port)
        # the appender writes into the node's own queue: 6 samples in, blocks of 4 out
        self.assertEqual(first.to_list(), [1, 2, 3, 4])
        self.assertEqual((first.start_time(), first.end_time()), (0.0, 4 / 16000))
        self.assertEqual(second.to_list(), [5, 6])
        self.assertTrue(end.is_eos())
        self.assertEqual(queue_sizes, [0, 4])  # 12 bytes appended, 8 taken, then 4 left when it ended the stream

    def test_byte_queue_takes_contiguous_data_only(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        network = librasr.Network(config, False)
        network.build_from_string(STREAM_NETWORK)
        node = network.get_node("input")
        errors = []

        def append(queue):
            for data in (b"\x01\x00", np.array([[1, 2], [3, 4]], dtype=np.int16)[:, 0]):
                try:
                    queue.append(data)
                except ValueError as error:
                    errors.append(str(error))
            node.set_eos(True)

        node.set_byte_stream_appender(append)
        node.set_eos(False)
        network.configure()
        port = network.get_output("out")
        self.assertEqual(network.get_data(port).to_list(), [1])
        self.assertEqual(len(errors), 1)
        self.assertIn("contiguous", errors[0])

    def test_flow_vector_types(self):
        for name, dtype in (
            ("VectorU8", np.uint8),
            ("VectorS8", np.int8),
            ("VectorU16", np.uint16),
            ("VectorS16", np.int16),
            ("VectorU32", np.uint32),
            ("VectorF32", np.float32),
            ("VectorF64", np.float64),
            ("VectorComplexF32", np.complex64),
            ("VectorComplexF64", np.complex128),
        ):
            with self.subTest(name=name):
                vector = getattr(librasr, name)([1, 2, 3])
                self.assertIsInstance(vector, librasr.Timestamp)
                self.assertEqual(len(vector), 3)
                self.assertEqual(vector.to_list(), [1, 2, 3])
                self.assertEqual(np.asarray(vector).dtype, dtype)

    def test_flow_vector_is_read_only(self):
        vector = librasr.VectorF32([1.0, 2.0], 0.5, 1.5)
        self.assertEqual((vector.start_time(), vector.end_time()), (0.5, 1.5))
        self.assertEqual(vector.datatype().name(), "vector-f32")
        self.assertEqual(list(vector), [1.0, 2.0])
        with self.assertRaises(IndexError):
            vector[2]
        with self.assertRaises(TypeError):
            vector[0] = 5.0
        view = np.asarray(vector)
        self.assertFalse(view.flags.writeable)
        with self.assertRaises(ValueError):
            view[0] = 5.0

    def test_numpy_view_shares_memory_and_keeps_the_vector_alive(self):
        vector = librasr.VectorF32([1.0, 2.0, 3.0])
        first, second = np.asarray(vector), np.asarray(vector)
        self.assertTrue(np.shares_memory(first, second))
        vector_ref = weakref.ref(vector)
        del vector
        gc.collect()
        self.assertIsNotNone(vector_ref())  # the views keep the vector alive
        self.assertEqual(first.tolist(), [1.0, 2.0, 3.0])
        del first, second
        gc.collect()
        self.assertIsNone(vector_ref())

    def test_flow_data_source_yields_scaled_samples(self):
        with wave.open(str(AUDIO_FILE)) as audio:
            rate = audio.getframerate()
            samples = array("h")
            samples.frombytes(audio.readframes(160))
        source = make_data_source("0.01")
        source.configure_all()
        values, starts = [], []
        while data := source.get_data(0):
            self.assertIsInstance(data, librasr.VectorF32)
            values.extend(np.asarray(data).tolist())
            starts.append(data.start_time())
        self.assertEqual(len(values), 160)
        np.testing.assert_allclose(values, np.array(samples, dtype=np.float64) * SAMPLE_SCALE, rtol=1e-6)
        np.testing.assert_allclose(starts, np.arange(160) / rate, atol=1e-9)

    def test_feature_from_flow_vector(self):
        feature = librasr.Feature(librasr.VectorF32([1.0, 2.0], 0.0, 0.1))
        self.assertEqual(list(feature.main_stream()), [1.0, 2.0])
        self.assertEqual((feature.timestamp().start_time(), feature.timestamp().end_time()), (0.0, 0.1))

        feature = librasr.Feature()
        feature.take(librasr.VectorF32([3.0], 0.2, 0.3))
        self.assertEqual(list(feature.main_stream()), [3.0])
        self.assertEqual(feature.timestamp().start_time(), 0.2)

    def test_sentinels(self):
        eos, ood = librasr.Data.eos(), librasr.Data.ood()
        self.assertFalse(eos)
        self.assertFalse(ood)
        self.assertTrue(eos.is_eos() and eos.is_sentinel() and not eos.is_ood())
        self.assertTrue(ood.is_ood() and ood.is_sentinel() and not ood.is_eos())
        self.assertTrue(librasr.Data.eos().is_eos())  # a second wrapper of the same sentinel

        data = librasr.VectorF32([])
        self.assertTrue(data)  # data is truthy even when empty
        self.assertFalse(data.is_sentinel())

    def test_attributes(self):
        attributes = librasr.Attributes()
        attributes.set("datatype", "vector-f32")
        attributes.set("sample-rate", "16000")
        self.assertEqual(attributes.get("datatype"), "vector-f32")
        attributes.remove("sample-rate")
        self.assertEqual(attributes.get("sample-rate"), "")
        self.assertEqual(librasr.VectorF32.datatype_name, "vector-f32")
        self.assertEqual(librasr.VectorS16.datatype_name, "vector-s16")

    def test_push_data_ood_more_data_eos(self):
        network, port_in, port_out = make_multiply_network()

        self.assertTrue(network.put_data(port_in, librasr.VectorF32([1.0, 3.0], 0.0, 0.01)))
        data = network.get_data(port_out)
        self.assertIsInstance(data, librasr.VectorF32)
        self.assertEqual(data.to_list(), [2.0, 6.0])
        self.assertEqual((data.start_time(), data.end_time()), (0.0, 0.01))

        network.put_ood(port_in)
        data = network.get_data(port_out)
        self.assertFalse(data)
        self.assertTrue(data.is_ood())

        network.put_data(port_in, librasr.VectorF32([5.0], 0.01, 0.02))
        self.assertEqual(network.get_data(port_out).to_list(), [10.0])

        network.put_eos(port_in)
        data = network.get_data(port_out)
        self.assertFalse(data)
        self.assertTrue(data.is_eos())

    def test_pull_without_queued_input_repeats_the_last_sentinel(self):
        # Network::work re-sends the last sentinel put on the input; before any input that is EOS.
        network, port_in, port_out = make_multiply_network()
        self.assertTrue(network.get_data(port_out).is_eos())

        network.put_data(port_in, librasr.VectorF32([1.0]))
        network.put_ood(port_in)
        self.assertEqual(network.get_data(port_out).to_list(), [2.0])
        self.assertTrue(network.get_data(port_out).is_ood())
        self.assertTrue(network.get_data(port_out).is_ood())

        network.put_data(port_in, librasr.VectorF32([2.0]))
        self.assertEqual(network.get_data(port_out).to_list(), [4.0])

    def test_put_data_accepts_sentinels(self):
        network, port_in, port_out = make_multiply_network()
        network.put_data(port_in, librasr.VectorF32([1.0]))
        network.put_data(port_in, librasr.Data.ood())
        values = []
        while data := network.get_data(port_out):
            values.extend(data.to_list())
        self.assertEqual(values, [2.0])
        self.assertTrue(data.is_ood())

        network.put_data(port_in, librasr.Data.eos())
        self.assertTrue(network.get_data(port_out).is_eos())

    def test_invalid_ports_raise_instead_of_aborting(self):
        network, port_in, port_out = make_multiply_network()
        for call in (
            lambda: network.get_data(7),
            lambda: network.output_name(7),
            lambda: network.get_attribute(7, "datatype"),
            lambda: network.put_data(7, librasr.VectorF32([1.0])),
            lambda: network.put_eos(7),
            lambda: network.put_ood(7),
            lambda: network.put_attributes(7, librasr.Attributes()),
        ):
            with self.assertRaisesRegex(IndexError, "port 7"):
                call()
        # the network is still usable afterwards
        network.put_data(port_in, librasr.VectorF32([1.0]))
        self.assertEqual(network.get_data(port_out).to_list(), [2.0])

    def test_mm_feature_stream_access(self):
        feature = librasr.MmFeature(0)
        feature.add(librasr.FeatureVector([1.0]))
        feature.add(librasr.FeatureVector([2.0, 3.0]))
        self.assertEqual(len(feature), 2)
        self.assertEqual(list(feature[0]), [1.0])
        self.assertEqual(list(feature[1]), [2.0, 3.0])
        self.assertEqual([list(stream) for stream in feature], [[1.0], [2.0, 3.0]])
        with self.assertRaises(IndexError):
            feature[2]

    def test_aggregate_vector(self):
        first, second = librasr.VectorF32([1.0, 2.0]), librasr.VectorF32([3.0])
        aggregate = librasr.AggregateVectorF32([first, second], 0.5, 0.6)
        self.assertIsInstance(aggregate, librasr.Timestamp)
        self.assertEqual((aggregate.start_time(), aggregate.end_time()), (0.5, 0.6))
        self.assertEqual(len(aggregate), 2)
        self.assertIsInstance(aggregate[1], librasr.VectorF32)
        self.assertEqual([vector.to_list() for vector in aggregate], [[1.0, 2.0], [3.0]])
        with self.assertRaises(IndexError):
            aggregate[2]
        with self.assertRaises(TypeError):
            aggregate[0] = second  # read-only, like the vectors
        self.assertTrue(aggregate[0].is_same_object(first))  # holds the vectors, no copies
        self.assertEqual(len(librasr.AggregateVectorF32([])), 0)
        self.assertNotEqual(librasr.AggregateVectorF32.datatype_name, librasr.VectorF32.datatype_name)

    def test_flow_data_has_no_value_equality(self):
        # Flow::Data::operator== is a defect() in C++; identity is compared with is_same_object
        vector = librasr.VectorF32([1.0])
        self.assertFalse(vector == librasr.VectorF32([1.0]))
        self.assertTrue(vector == vector)
        self.assertFalse(librasr.Data.eos() == librasr.Data.ood())
        self.assertTrue(librasr.Data.eos().is_same_object(librasr.Data.eos()))
        self.assertEqual(len({vector, vector}), 1)  # hashable

    def test_none_is_rejected_where_flow_data_is_expected(self):
        for call in (
            lambda: librasr.Feature(None),
            lambda: librasr.Feature().take(None),
            lambda: librasr.MmFeature(0).add(None),
            lambda: librasr.MmFeature(1).set(0, None),
        ):
            with self.assertRaises(TypeError):
                call()
        with self.assertRaises(ValueError):
            librasr.AggregateVectorF32([librasr.VectorF32([1.0]), None])
        network, port_in, port_out = make_multiply_network()
        with self.assertRaises(TypeError):
            network.put_data(port_in, None)
        # the network still works
        network.put_data(port_in, librasr.VectorF32([1.5]))
        self.assertEqual(network.get_data(port_out).to_list(), [3.0])

    def test_mm_feature_index_checks(self):
        feature = librasr.MmFeature(1)
        vector = librasr.FeatureVector([1.0])
        with self.assertRaises(IndexError):
            feature.set(1, vector)
        with self.assertRaises(IndexError):
            feature.set([0, 7], vector)
        with self.assertRaises(IndexError):
            librasr.Feature().main_stream()

    def test_network_input_checks(self):
        network, port_in, port_out = make_multiply_network()
        with self.assertRaises(TypeError):
            network.put_data(port_in, librasr.VectorF64([1.0]))  # the port takes vector-f32
        network.put_data(port_in, librasr.VectorF32([1.0]))
        self.assertEqual(network.get_data(port_out).to_list(), [2.0])

        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        unlinked = librasr.Network(config, False)
        unlinked.build_from_string(MULTIPLY_NETWORK.replace('<in name="in"/>', '<in name="in"/>\n  <in name="unused"/>'))
        port = unlinked.get_input("unused")
        for call in (
            lambda: unlinked.put_data(port, librasr.VectorF32([1.0])),
            lambda: unlinked.put_eos(port),
            lambda: unlinked.put_ood(port),
            lambda: unlinked.put_attributes(port, librasr.Attributes()),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertFalse(hasattr(unlinked, "work"))
        self.assertFalse(hasattr(unlinked, "get_remaining_data_len"))

        # reset() skips an unlinked input or output
        attributes = librasr.Attributes()
        attributes.set("datatype", librasr.VectorF32.datatype_name)
        unlinked_output = librasr.Network(config, False)
        unlinked_output.build_from_string(MULTIPLY_NETWORK.replace('<out name="out"/>', '<out name="out"/>\n  <out name="unused"/>'))
        for net in (unlinked, unlinked_output):
            net_in, net_out = net.get_input("in"), net.get_output("out")
            net.put_attributes(net_in, attributes)
            net.configure()
            net.reset()
            net.put_attributes(net_in, attributes)
            net.put_data(net_in, librasr.VectorF32([3.0]))
            self.assertEqual(net.get_data(net_out).to_list(), [6.0])

        unknown = librasr.Attributes()
        unknown.set("datatype", "vector-f23")
        with self.assertRaises(ValueError):
            network.put_attributes(port_in, unknown)

    def test_copy_gives_data_that_can_be_changed_privately(self):
        vector = librasr.VectorF32([1.0, 2.0], 0.5, 1.5)
        copy = vector.copy()
        self.assertIsInstance(copy, librasr.VectorF32)
        self.assertFalse(copy.is_same_object(vector))
        self.assertEqual((copy.to_list(), copy.start_time(), copy.end_time()), ([1.0, 2.0], 0.5, 1.5))
        copy.set_start_time(0.0)
        copy.expand_timestamp(librasr.Timestamp(0.0, 9.0))
        self.assertEqual((copy.start_time(), copy.end_time()), (0.0, 9.0))
        self.assertEqual((vector.start_time(), vector.end_time()), (0.5, 1.5))  # the original is unchanged

        timestamp = librasr.Timestamp(0.25, 0.75).copy()  # Timestamp has no clone() of its own in C++
        self.assertIsInstance(timestamp, librasr.Timestamp)
        self.assertEqual((timestamp.start_time(), timestamp.end_time()), (0.25, 0.75))

        element = librasr.VectorF32([3.0])
        aggregate = librasr.AggregateVectorF32([element], 0.5, 1.5).copy()
        self.assertIsInstance(aggregate, librasr.AggregateVectorF32)
        self.assertTrue(aggregate[0].is_same_object(element))  # the copy holds the same vectors
        self.assertTrue(librasr.Data.eos().copy().is_eos())

    def test_data_from_the_network_is_shared(self):
        # "doubled" and the aggregate's second stream get the same vector: changing it in place shows in both, as in C++
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set("file", str(DATA_DIR / "multistream.flow"))
        source = librasr.FlowDataSource(config, True)
        source.set_parameter("input-file", str(AUDIO_FILE))
        source.set_parameter("start-time", "0.0")
        source.set_parameter("end-time", "0.01")
        source.set_parameter("track", "0")
        source.configure_all()
        doubled = source.get_data(source.get_output("doubled"))
        aggregate = source.get_data(source.get_output("features"))
        self.assertTrue(aggregate[1].is_same_object(doubled))
        private = doubled.copy()
        private.set_start_time(42.0)
        self.assertNotEqual(aggregate[1].start_time(), 42.0)

    def test_feature_take_rejects_other_data(self):
        feature = librasr.Feature(librasr.VectorF32([1.0], 0.0, 0.1))
        for data in (librasr.VectorF64([2.0]), librasr.Timestamp(0.0, 1.0)):
            with self.assertRaises(TypeError):
                feature.take(data)
        self.assertEqual([list(stream) for stream in feature], [[1.0]])  # unchanged

    def test_data_source_convert_is_not_bound(self):
        # Feature(data) covers it; see the comment in Flow.cc
        self.assertFalse(hasattr(librasr.DataSource, "convert"))
        with self.assertRaises(TypeError):
            librasr.Feature(librasr.Timestamp(0.0, 1.0))  # where DataSource::convert would log an error and fail

    def test_feature_from_aggregate_has_one_stream_per_vector(self):
        aggregate = librasr.AggregateVectorF32([librasr.VectorF32([1.0, 2.0]), librasr.VectorF32([3.0])], 0.5, 0.6)
        taken = librasr.Feature()
        taken.take(aggregate)
        for feature in (librasr.Feature(aggregate), taken):
            self.assertEqual([list(stream) for stream in feature], [[1.0, 2.0], [3.0]])
            self.assertEqual((feature.timestamp().start_time(), feature.timestamp().end_time()), (0.5, 0.6))
        # taking copies shared data, so the aggregate and its vectors are unchanged
        self.assertEqual([vector.to_list() for vector in aggregate], [[1.0, 2.0], [3.0]])

    def test_put_and_get_aggregates_through_a_network(self):
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        network = librasr.Network(config, False)
        network.build_from_string(
            """
            <network name="network">
              <in name="in"/>
              <out name="out"/>
              <node name="split" filter="generic-disaggregation-vector-f32"/>
              <node name="join" filter="generic-aggregation-vector-f32"/>
              <link from="network:in" to="split"/>
              <link from="split:0" to="join:0"/>
              <link from="join" to="network:out"/>
            </network>
            """
        )
        port_in, port_out = network.get_input("in"), network.get_output("out")
        attributes = librasr.Attributes()
        attributes.set("datatype", librasr.AggregateVectorF32.datatype_name)
        network.put_attributes(port_in, attributes)
        network.configure()
        network.put_data(port_in, librasr.AggregateVectorF32([librasr.VectorF32([1.0], 0.0, 0.1), librasr.VectorF32([2.0], 0.0, 0.1)], 0.0, 0.1))
        network.put_eos(port_in)
        data = network.get_data(port_out)
        # split forwards component 0 of the aggregate put in (with its own times), join wraps it into a new aggregate
        self.assertIsInstance(data, librasr.AggregateVectorF32)  # not a bare Data
        self.assertEqual([vector.to_list() for vector in data], [[1.0]])
        self.assertEqual((data.start_time(), data.end_time()), (0.0, 0.1))
        self.assertTrue(network.get_data(port_out).is_eos())  # the disaggregation node forwards EOS


if __name__ == "__main__":
    unittest.main()
