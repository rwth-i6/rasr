"""
Tests for the BatchedSearchAlgorithm of librasr with a handwritten search kernel. Requires librasr to be importable, e.g.
via PYTHONPATH, as well as PyTorch, safetensors and a CUDA device; skipped without them.

Run with: python3 src/Test/LibRASR_BatchedSearch.py
"""

import pathlib
import tempfile
import unittest

try:
    import torch
    from safetensors.torch import save_file

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

import librasr  # After torch, whose libraries it uses

LABELS = 1024
LAYERS = [f"decoder.prediction.dec_rnn.lstm.{kind}_{layer}" for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh") for layer in ("l0", "l1")]


def copying_model():
    """Parakeet model that finds label i with duration 1 in a frame whose value i is 1"""
    weights = {name: torch.zeros(2560, 640) if "weight" in name else torch.zeros(2560) for name in LAYERS}
    output_bias = torch.zeros(LABELS + 6)
    output_bias[LABELS + 2] = 1
    return weights | {
        "decoder.prediction.embed.weight": torch.zeros(LABELS + 1, 640),
        "joint.pred.weight": torch.zeros(640, 640),
        "joint.pred.bias": torch.zeros(640),
        "joint.enc.weight": torch.eye(640, 1024),
        "joint.enc.bias": torch.zeros(640),
        "joint.joint_net.2.weight": torch.eye(LABELS + 6, 640),
        "joint.joint_net.2.bias": output_bias,
    }


def states(labels):
    """Encoder states of shape [B, T, F] for nested lists of labels"""
    return torch.nn.functional.one_hot(torch.tensor(labels), 1024).float().cuda()


@unittest.skipUnless(HAS_CUDA, "needs PyTorch, safetensors and a CUDA device")
class TestAddSegments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        model, vocab = pathlib.Path(directory.name, "model.safetensors"), pathlib.Path(directory.name, "vocab.txt")
        save_file(copying_model(), str(model))
        vocab.write_text("".join(f"w{i}\n" for i in range(LABELS)))
        config = librasr.Configuration()
        config.set("*.log.channel", "nil")
        config.set("*.lexicon.file", f"vocab-text:{vocab}")
        config.set("*.search-algorithm.kernel", "parakeet-tdt-v2_greedy_offline_v1")
        config.set("*.search-algorithm.model-file", str(model))
        config.set("*.search-algorithm.max-segments", 3)
        config.set("*.search-algorithm.max-segment-frames", 4)
        cls.config = config

    def setUp(self):
        self.search = librasr.BatchedSearchAlgorithm(self.config)

    def words(self, segments):
        return [" ".join(t.lemma for t in self.search.get_current_best_traceback(s)) for s in segments]

    def test_decodes_each_segment_up_to_its_length(self):
        for features in (states([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), states([[1, 2, 3], [4, 5, 6], [7, 8, 9]]).cpu().numpy()):
            segments = self.search.add_segments(features, [3, 2, 0])
            self.assertTrue(self.search.decode_step())
            self.assertEqual(self.words(segments), ["w1 w2 w3", "w4 w5", ""])
            for segment in segments:
                self.search.remove_segment(segment)

    def test_can_be_combined_with_single_segments(self):
        single = self.search.add_segment()
        self.search.put_features(single, states([10, 11]))
        segments = self.search.add_segments(states([[1], [2]]), [1, 1])
        self.search.signal_no_more_features(single)
        self.assertTrue(self.search.decode_step())
        self.assertEqual(self.words([single, *segments]), ["w10 w11", "w1", "w2"])

    def test_invalid_batch_adds_no_segment(self):
        self.search.add_segment()
        batch = states([[1, 2], [3, 4]])
        invalid = [
            (batch, [2]),  # Wrong number of lengths
            (batch, [2, 3]),  # Longer than the tensor
            (batch[0], [2]),  # No batch dimension
            (batch[..., :5].contiguous(), [2, 2]),  # Wrong feature size
            (states([[1], [2], [3]]), [1, 1, 1]),  # Only space for two more segments
            (states([[1] * 5] * 2), [1, 5]),  # Longer than max-segment-frames
        ]
        for features, lengths in invalid:
            with self.subTest(shape=features.shape, lengths=lengths), self.assertRaises(Exception):
                self.search.add_segments(features, lengths)
            self.assertFalse(self.search.decode_step())
        self.assertEqual(len(self.search.add_segments(batch, [2, 2])), 2)


if __name__ == "__main__":
    unittest.main()
