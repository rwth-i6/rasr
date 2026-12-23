"""
Tests for features in CUDA memory that are passed to librasr. Requires librasr to be importable, e.g. via PYTHONPATH,
as well as PyTorch and a CUDA device; skipped without them.

Run with: python3 src/Test/LibRASR_CudaFeatures.py
"""

import tempfile
import unittest

import numpy as np

import librasr
from LibRASR_LabelScorer import BLANK_VOCAB, FrameScorer, create_search

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

# The features are the scores of the labels
FEATURES = np.array([[9, 1, 8], [2, 7, 9], [9, 8, 3], [1, 5, 6]], dtype=np.float32)
LEMMAS = ["A", "<blank>", "B", "<blank>"]


def result(traceback: list) -> list[tuple]:
    return [(item.lemma, item.am_score, item.start_time, item.end_time) for item in traceback]


class UnversionedDlpackTensor:
    """Tensor of a library that only supports DLPack < 1.0"""

    def __init__(self, tensor) -> None:
        self.tensor = tensor

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()

    def __dlpack__(self, *, stream=None):
        return self.tensor.__dlpack__(stream=stream)


@unittest.skipUnless(HAS_CUDA, "requires PyTorch and a CUDA device")
class CudaFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # There can only be one `SearchAlgorithm` per process. Half of the scores come from a python label scorer, the
        # other half from one that keeps the features until they are needed.
        with tempfile.TemporaryDirectory() as directory:
            params = {
                "blank-label-index": "0",
                "label-scorer.type": "combine",
                "label-scorer.num-scorers": "2",
                "label-scorer.scorer-1.type": "python-test-scorer",
                "label-scorer.scorer-1.scale": "0.5",
                "label-scorer.scorer-2.type": "no-op",
                "label-scorer.scorer-2.scale": "0.5",
            }
            cls.search = create_search(BLANK_VOCAB, FrameScorer, "lexiconfree-timesync-beam-search", directory, **params)
        cls.expected = result(cls.search.recognize_segment(FEATURES))

    def recognize(self, features) -> list[tuple]:
        return result(self.search.recognize_segment(features))

    def test_same_result_as_numpy(self) -> None:
        self.assertEqual([item[0] for item in self.expected], LEMMAS)
        self.assertEqual([item[1] for item in self.expected], [1.0, 3.0, 6.0, 7.0])
        features = torch.tensor(FEATURES, device="cuda")
        for name, tensor in {"2d": features, "3d": features[None], "unversioned": UnversionedDlpackTensor(features)}.items():
            with self.subTest(name):
                self.assertEqual(self.recognize(tensor), self.expected)
        with self.subTest("n-best"):
            self.assertEqual(result(self.search.recognize_segment_n_best(features, 1)[0])[0][0], LEMMAS[0])

    def test_parts_of_a_tensor(self) -> None:
        padded = torch.nn.functional.pad(torch.tensor(FEATURES, device="cuda"), (0, 0, 2, 3), value=-100.0)
        self.assertEqual(self.recognize(padded[2:-3]), self.expected)

        self.search.enter_segment()
        self.search.put_feature(padded[2])
        self.search.put_features(padded[3:5])
        self.search.put_feature(FEATURES[3])
        self.search.finish_segment()
        self.assertEqual(result(self.search.get_current_best_traceback()), self.expected)

    # The tensor is passed while the GPU still computes it
    def test_unfinished_tensor(self) -> None:
        matrix = torch.rand(8192, 8192, device="cuda") / 8192
        source = torch.tensor(FEATURES, device="cuda")

        def compute_features():
            features = torch.full(FEATURES.shape, -1.0, device="cuda")
            product = matrix
            for _ in range(20):
                product = product @ matrix
            return features.copy_(source + 0.0 * product[0, 0])

        compute_features()  # The first use of a kernel waits for the GPU
        stream = torch.cuda.Stream()
        for name, context in {"default stream": torch.cuda.stream(None), "other stream": torch.cuda.stream(stream)}.items():
            with self.subTest(name), context:
                torch.cuda.synchronize()
                features = compute_features()
                self.assertFalse(torch.cuda.current_stream().query(), "The tensor is finished too early for this test")
                self.assertEqual(self.recognize(features), self.expected)

    def test_tensor_is_released_after_its_segment(self) -> None:
        self.search.enter_segment()
        before = torch.cuda.memory_allocated()
        features = torch.tensor(FEATURES, device="cuda")
        self.search.put_features(features)
        del features
        self.assertGreater(torch.cuda.memory_allocated(), before)
        self.search.finish_segment()
        self.assertEqual(result(self.search.get_current_best_traceback()), self.expected)
        self.search.enter_segment()
        self.assertEqual(torch.cuda.memory_allocated(), before)

    # Rejected tensors don't affect the current segment
    def test_unsupported_tensors(self) -> None:
        features = torch.tensor(FEATURES, device="cuda")
        self.search.enter_segment()
        before = torch.cuda.memory_allocated()
        with self.assertRaisesRegex(TypeError, "float32"):
            self.search.put_features(features.half())
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.search.put_features(features[:3].T)
        with self.assertRaisesRegex(BufferError, "require gradient"):
            self.search.put_features(features.clone().requires_grad_())
        self.assertEqual(torch.cuda.memory_allocated(), before)
        self.search.put_features(features)
        self.search.finish_segment()
        self.assertEqual(result(self.search.get_current_best_traceback()), self.expected)

    def test_host_features(self) -> None:
        for name, features in {"list": FEATURES.tolist(), "torch": torch.tensor(FEATURES), "float64": FEATURES.astype(np.float64)}.items():
            with self.subTest(name):
                self.assertEqual(self.recognize(features), self.expected)
        with self.assertRaises((TypeError, ValueError)):
            self.search.put_features("no features")


if __name__ == "__main__":
    unittest.main()
