"""
Tests for the label scorer bindings of librasr. Requires librasr to be importable, e.g. via PYTHONPATH.

Run with: python3 src/Test/LibRASR_LabelScorer.py
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import librasr

BLANK_VOCAB = ["<blank>", "A", "B"]
SENTENCE_END_VOCAB = ["A", "B", "</s>"]
BLANK_SENTENCE_END_VOCAB = ["<blank>", "A", "B", "</s>"]
FAILING_METHODS = [
    "add_inputs",
    "get_initial_scoring_context",
    "extended_scoring_context",
    "compute_scores_with_times",
    "signal_no_more_features",
]


def frame_scores(vocab: list[str], labels: list[str]) -> list[list[float]]:
    """Features whose row t holds the scores of all labels in frame t, preferring `labels[t]`."""
    return [[0.0 if token == label else 10.0 for token in vocab] for label in labels]


class FrameScorer(librasr.LabelScorer):
    """The scoring context is the frame index and the features of a frame are the scores of all labels."""

    def __init__(self, config: librasr.Configuration) -> None:
        super().__init__(config)
        self.frames: list[list[float]] = []

    def reset(self) -> None:
        self.frames = []

    def signal_no_more_features(self) -> None:
        pass

    def get_initial_scoring_context(self) -> object:
        return 0

    def allowed_transition_types(self) -> list[librasr.TransitionType]:
        return list(librasr.TransitionType.__members__.values())

    def extended_scoring_context(self, context: object, next_token: int, transition_type: librasr.TransitionType) -> object:
        return context + 1

    def add_inputs(self, inputs) -> None:
        self.frames.extend(row.tolist() for row in inputs)

    def compute_scores_with_times(self, contexts: list) -> list:
        return [(self.frames[t], t) if t < len(self.frames) else None for t in contexts]


class RnntScorer(FrameScorer):
    """The scoring context is the frame index and the number of labels emitted in it. Blank (index 0) moves to the next
    frame, after one label only blank is cheap."""

    def get_initial_scoring_context(self) -> object:
        return (0, 0)

    def extended_scoring_context(self, context: object, next_token: int, transition_type: librasr.TransitionType) -> object:
        frame, num_labels = context
        return (frame + 1, 0) if next_token == 0 else (frame, num_labels + 1)

    def compute_scores_with_times(self, contexts: list) -> list:
        result = []
        for frame, num_labels in contexts:
            if frame >= len(self.frames):
                result.append(None)
            elif num_labels == 0:
                result.append((self.frames[frame], frame))
            else:
                result.append(([0.0] + [10.0] * (len(self.frames[frame]) - 1), frame))
        return result


class FailingScorer(FrameScorer):
    """Raises `failing_exception` in the method named by `failing_method` while it is set."""

    failing_method: str | None = None
    failing_exception: type[BaseException] = RuntimeError

    def check(self, name: str) -> None:
        if name == FailingScorer.failing_method:
            raise FailingScorer.failing_exception(f"boom in {name}")

    def signal_no_more_features(self) -> None:
        self.check("signal_no_more_features")

    def get_initial_scoring_context(self) -> object:
        self.check("get_initial_scoring_context")
        return super().get_initial_scoring_context()

    def extended_scoring_context(self, context: object, next_token: int, transition_type: librasr.TransitionType) -> object:
        self.check("extended_scoring_context")
        return super().extended_scoring_context(context, next_token, transition_type)

    def add_inputs(self, inputs) -> None:
        self.check("add_inputs")
        super().add_inputs(inputs)

    def compute_scores_with_times(self, contexts: list) -> list:
        self.check("compute_scores_with_times")
        return super().compute_scores_with_times(contexts)


class LabelTokenizer(librasr.Tokenizer):
    """Tokenizes space-separated labels of `BLANK_SENTENCE_END_VOCAB` into their label indices."""

    def __init__(self, config: librasr.Configuration) -> None:
        super().__init__(config)
        self.vocab = BLANK_SENTENCE_END_VOCAB

    # Raises ValueError for labels that are not part of the vocabulary
    def encode(self, text: str) -> list[int]:
        return [self.vocab.index(token) for token in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.vocab[id] for id in ids)

    def vocabulary_size(self) -> int:
        return len(self.vocab)

    def token_str_to_id(self, token: str) -> int | None:
        return self.vocab.index(token) if token in self.vocab else None

    def token_id_to_str(self, id: int) -> str:
        return self.vocab[id]

    def word_boundary_marks(self, id: int) -> librasr.Tokenizer.WordBoundaryMarks:
        return librasr.Tokenizer.WordBoundaryMarks(before=True, after=True)


def create_search(vocab: list[str], scorer_cls: type, search_type: str, directory: str, **params: str) -> librasr.SearchAlgorithm:
    vocab_file = Path(directory) / "vocab.txt"
    vocab_file.write_text("".join(f"{token}\n" for token in vocab))
    librasr.register_label_scorer_type("python-test-scorer", scorer_cls)
    config = librasr.Configuration()
    config.set("*.log.channel", "nil")
    config.set("*.lexicon.file", f"vocab-text:{vocab_file}")
    config.set("*.search-algorithm.type", search_type)
    config.set("*.label-scorer.type", "python-test-scorer")
    config.set("*.max-beam-size", "4")
    for key, value in params.items():
        config.set(f"*.{key}", value)
    return librasr.SearchAlgorithm(config)


def lemmas(traceback: list) -> list[str]:
    return [item.lemma for item in traceback]


def labels(traceback: list) -> list[str]:
    """Lemmas without blank and sentence end."""
    return [lemma for lemma in lemmas(traceback) if lemma not in ("<blank>", "</s>")]


def error_of(call) -> str | None:
    try:
        call()
    except RuntimeError as error:
        return str(error)
    return None


# Scenarios run in a subprocess each, since there can only be one `SearchAlgorithm` per process. They return a JSON
# serializable result, which is printed on a line of its own since RASR writes to stdout as well.
RESULT_PREFIX = "result: "
SCENARIO_FLAG = "--scenario"


def recognize_timesync(directory: str) -> object:
    search = create_search(BLANK_VOCAB, FrameScorer, "lexiconfree-timesync-beam-search", directory, **{"blank-label-index": "0", "collapse-repeated-labels": "true"})
    return lemmas(search.recognize_segment(frame_scores(BLANK_VOCAB, ["A", "<blank>", "B", "B"])))


def recognize_labelsync(directory: str) -> object:
    search = create_search(SENTENCE_END_VOCAB, FrameScorer, "lexiconfree-labelsync-beam-search", directory, **{"sentence-end-label-index": "2", "max-labels-per-timestep": "2"})
    return lemmas(search.recognize_segment(frame_scores(SENTENCE_END_VOCAB, ["A", "B", "</s>"])))


def recognize_rnnt(directory: str) -> object:
    search = create_search(BLANK_VOCAB, RnntScorer, "lexiconfree-rnnt-timesync-beam-search", directory, **{"blank-label-index": "0"})
    return lemmas(search.recognize_segment(frame_scores(BLANK_VOCAB, ["A", "<blank>", "B"])))


# The `FrameScorer` and the forced-sequence scorer as separate label scorers of the search. Not via `combine`, which
# drops the score as soon as one sub-scorer has none, as the `FrameScorer` for the sentence end.
FORCED_PARAMS = {
    "num-label-scorers": "2",
    "label-scorer-1.type": "python-test-scorer",
    "label-scorer-2.type": "forced-sequence",
    "max-beam-size": "4 4",
}
# The best path without forcing is "A B"
FORCED_FEATURES = ["A", "<blank>", "B", "B"]


def create_forced_timesync(directory: str, **params: str) -> tuple[librasr.SearchAlgorithm, object]:
    search = create_search(
        BLANK_SENTENCE_END_VOCAB,
        FrameScorer,
        "lexiconfree-timesync-beam-search",
        directory,
        **{"blank-label-index": "0", "sentence-end-label-index": "3", "collapse-repeated-labels": "true"},
        **FORCED_PARAMS,
        **params,
    )
    return search, search.model_combination().label_scorer(1).label_scorer()


def forced_timesync(directory: str) -> object:
    search, forced = create_forced_timesync(directory)
    features = frame_scores(BLANK_SENTENCE_END_VOCAB, FORCED_FEATURES)
    forced.set_target_sequence([1, 2])
    best = labels(search.recognize_segment(features))
    forced.set_target_sequence([2, 1])
    deviating = labels(search.recognize_segment(features))
    # The target is kept until it is replaced
    kept = labels(search.recognize_segment(features))
    return {"best": best, "deviating": deviating, "kept": kept}


def forced_labelsync(directory: str) -> object:
    search = create_search(
        SENTENCE_END_VOCAB,
        FrameScorer,
        "lexiconfree-labelsync-beam-search",
        directory,
        **{"sentence-end-label-index": "2", "max-labels-per-timestep": "2"},
        **FORCED_PARAMS,
    )
    forced = search.model_combination().label_scorer(1).label_scorer()
    forced.set_target_sequence([1, 0])
    return lemmas(search.recognize_segment(frame_scores(SENTENCE_END_VOCAB, ["A", "B", "</s>"])))


def forced_text(directory: str) -> object:
    librasr.register_tokenizer_type("test-labels", LabelTokenizer)
    search, forced = create_forced_timesync(directory, **{"label-scorer-2.tokenizer.type": "test-labels"})
    forced.set_target_text("B A")
    result = labels(search.recognize_segment(frame_scores(BLANK_SENTENCE_END_VOCAB, FORCED_FEATURES)))
    return {"result": result, "unknown_label_error": error_of(lambda: forced.set_target_text("C"))}


def forced_text_without_tokenizer(directory: str) -> object:
    _, forced = create_forced_timesync(directory)
    return error_of(lambda: forced.set_target_text("B A"))


def fail(directory: str, method: str) -> object:
    FailingScorer.failing_method = method
    search = create_search(BLANK_VOCAB, FailingScorer, "lexiconfree-timesync-beam-search", directory, **{"blank-label-index": "0"})
    features = frame_scores(BLANK_VOCAB, ["A", "<blank>", "B"])
    error = error_of(lambda: search.recognize_segment(features))
    FailingScorer.failing_method = None
    error_after_failure = error_of(search.get_current_best_traceback)
    return {"error": error, "error_after_failure": error_after_failure, "next_segment": lemmas(search.recognize_segment(features))}


def interrupt(directory: str, method: str) -> object:
    FailingScorer.failing_method = method
    FailingScorer.failing_exception = KeyboardInterrupt
    search = create_search(BLANK_VOCAB, FailingScorer, "lexiconfree-timesync-beam-search", directory, **{"blank-label-index": "0"})
    features = frame_scores(BLANK_VOCAB, ["A", "<blank>", "B"])
    interrupted = None
    try:
        search.recognize_segment(features)
    except KeyboardInterrupt as exception:
        interrupted = str(exception)
    FailingScorer.failing_method = None
    error_after_interrupt = error_of(search.get_current_best_traceback)
    return {"interrupted": interrupted, "error_after_interrupt": error_after_interrupt, "next_segment": lemmas(search.recognize_segment(features))}


def run_scenario(name: str, *args: str) -> object:
    process = subprocess.run([sys.executable, __file__, SCENARIO_FLAG, name, *args], capture_output=True, text=True, timeout=60)
    if process.returncode != 0:
        raise AssertionError(f"Scenario {name} failed:\n{process.stderr}")
    return json.loads(next(line for line in process.stdout.splitlines() if line.startswith(RESULT_PREFIX))[len(RESULT_PREFIX) :])


class ForcedSequenceLabelScorerTest(unittest.TestCase):
    def test_timesync(self) -> None:
        result = run_scenario("forced_timesync")
        self.assertEqual(result["best"], ["A", "B"])
        self.assertEqual(result["deviating"], ["B", "A"])
        self.assertEqual(result["kept"], ["B", "A"])

    def test_labelsync(self) -> None:
        self.assertEqual(run_scenario("forced_labelsync"), ["B", "A", "</s>"])

    def test_target_text(self) -> None:
        result = run_scenario("forced_text")
        self.assertEqual(result["result"], ["B", "A"])
        self.assertIsNotNone(result["unknown_label_error"])

    def test_target_text_without_tokenizer(self) -> None:
        self.assertIn("No tokenizer configured", run_scenario("forced_text_without_tokenizer"))


class RegisterLabelScorerTest(unittest.TestCase):
    # RASR keeps the registered callable until after the interpreter has been finalized
    def test_exit_after_register(self) -> None:
        code = "import librasr; librasr.register_label_scorer_type('test-function', lambda config: None)"
        process = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(process.returncode, 0, process.stderr.decode())


class PythonLabelScorerSearchTest(unittest.TestCase):
    def test_timesync(self) -> None:
        self.assertEqual(run_scenario("recognize_timesync"), ["A", "<blank>", "B"])

    def test_labelsync(self) -> None:
        self.assertEqual(run_scenario("recognize_labelsync"), ["A", "B", "</s>"])

    def test_rnnt(self) -> None:
        self.assertEqual(run_scenario("recognize_rnnt"), ["A", "<blank>", "B", "<blank>"])

    # An exception in the label scorer fails the segment, which can't be continued, but the next segment works
    def test_exception_in_label_scorer(self) -> None:
        for method in FAILING_METHODS:
            with self.subTest(method=method):
                result = run_scenario("fail", method)
                self.assertIn(f"boom in {method}", result["error"])
                self.assertEqual(result["error_after_failure"], result["error"])
                self.assertEqual(result["next_segment"], ["A", "<blank>", "B"])

    # A KeyboardInterrupt in the label scorer propagates unchanged and cancels the segment, the next segment works
    def test_interrupt_in_label_scorer(self) -> None:
        for method in FAILING_METHODS:
            with self.subTest(method=method):
                result = run_scenario("interrupt", method)
                self.assertEqual(result["interrupted"], f"boom in {method}")
                self.assertIn("CANCELLED", result["error_after_interrupt"])
                self.assertEqual(result["next_segment"], ["A", "<blank>", "B"])


if __name__ == "__main__":
    if sys.argv[1:2] == [SCENARIO_FLAG]:
        with tempfile.TemporaryDirectory() as directory:
            print(RESULT_PREFIX + json.dumps(globals()[sys.argv[2]](directory, *sys.argv[3:])))
    else:
        unittest.main()
