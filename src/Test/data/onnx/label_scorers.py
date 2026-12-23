"""
Writes small ONNX models for the label scorers and returns the configuration of the label scorer that uses them.

The features have 3 dimensions, which are also the labels. `sum` is the sum of all frames passed as encoder states.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

F = 3
FLOAT = TensorProto.FLOAT
INT32 = TensorProto.INT32


def _write(path: Path, inputs: dict, outputs: dict, nodes: list, metadata: dict | None = None) -> str:
    def infos(tensors):
        return [helper.make_tensor_value_info(name, *spec) for name, spec in tensors.items()]

    axis = helper.make_tensor("axis_1", TensorProto.INT64, [1], [1])
    constants = [axis] if any("axis_1" in node.input for node in nodes) else []
    graph = helper.make_graph(nodes, "model", infos(inputs), infos(outputs), initializer=constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if metadata:
        helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return str(path)


def _node(op: str, inputs: list, output: str, **attributes):
    return helper.make_node(op, inputs, [output], **attributes)


def _to_float(name: str, output: str):
    return _node("Cast", [name], output, to=FLOAT)


ENCODER_STATES = {"encoder_states": (FLOAT, [1, "T", F])}
SUM = _node("ReduceSum", ["encoder_states", "axis_1"], "sum", keepdims=0)  # [1, F]


def _config(model: str, path: str, **io_map: str) -> dict:
    config = {f"{model}.session.file": path}
    config.update({f"{model}.io-map.{key.replace('_', '-')}": value for key, value in io_map.items()})
    return config


def no_context(directory: Path) -> dict:
    """scores = 2 * input_feature"""
    path = _write(
        directory / "no_context.onnx",
        {"input_feature": (FLOAT, [1, F])},
        {"scores": (FLOAT, [1, F])},
        [_node("Add", ["input_feature", "input_feature"], "scores")],
    )
    return {"type": "no-context-onnx", **_config("onnx-model", path, input_feature="input_feature", scores="scores")}


def _history_model(path: Path, first_input: dict, nodes: list, summand: str) -> str:
    """scores = `summand` + last label of the history"""
    return _write(
        path,
        {**first_input, "history": (INT32, ["B", 1])},
        {"scores": (FLOAT, ["B", F])},
        [*nodes, _to_float("history", "history_f"), _node("Add", ["history_f", summand], "scores")],
    )


def fixed_context_feature(directory: Path) -> dict:
    """scores = input_feature + last label"""
    path = _history_model(directory / "fixed_feature.onnx", {"input_feature": (FLOAT, [1, F])}, [], "input_feature")
    return {
        "type": "fixed-context-onnx",
        **_config("onnx-model", path, input_feature="input_feature", history="history", scores="scores"),
    }


def fixed_context_encoder_states(directory: Path) -> dict:
    """scores = sum + last label"""
    path = _history_model(directory / "fixed_states.onnx", ENCODER_STATES, [SUM], "sum")
    return {
        "type": "fixed-context-onnx",
        **_config("onnx-model", path, encoder_states="encoder_states", history="history", scores="scores"),
    }


def _full_context_model(path: Path, first_input: dict, nodes: list, summand: str) -> str:
    """scores = `summand` + history length"""
    return _write(
        path,
        {**first_input, "history": (INT32, ["B", "N"]), "history_size": (INT32, ["B"])},
        {"scores": (FLOAT, ["B", F])},
        [
            *nodes,
            _to_float("history_size", "history_size_f"),
            _node("Unsqueeze", ["history_size_f", "axis_1"], "history_size_2d"),
            _node("Add", ["history_size_2d", summand], "scores"),
        ],
    )


def full_context_feature(directory: Path) -> dict:
    """scores = input_feature + history length (with the start label)"""
    path = _full_context_model(directory / "full_feature.onnx", {"input_feature": (FLOAT, [1, F])}, [], "input_feature")
    return {
        "type": "full-context-onnx",
        **_config("onnx-model", path, input_feature="input_feature", history="history", history_size="history_size", scores="scores"),
    }


def full_context_encoder_states(directory: Path) -> dict:
    """scores = sum + history length (with the start label)"""
    path = _full_context_model(directory / "full_states.onnx", ENCODER_STATES, [SUM], "sum")
    return {
        "type": "full-context-onnx",
        **_config("onnx-model", path, encoder_states="encoder_states", history="history", history_size="history_size", scores="scores"),
    }


def _token_nodes(state: str) -> list:
    """state_out = `state` + token"""
    return [
        _to_float("token", "token_f"),
        _node("Unsqueeze", ["token_f", "axis_1"], "token_2d"),
        _node("Add", [state, "token_2d"], "state_out"),
    ]


def stateful(directory: Path) -> dict:
    """The initial state is `sum`, each token adds its index and another `sum`. scores = state"""
    initializer = _write(
        directory / "stateful_initializer.onnx",
        ENCODER_STATES,
        {"state_out": (FLOAT, [1, F])},
        [_node("ReduceSum", ["encoder_states", "axis_1"], "state_out", keepdims=0)],
        {"state_out": "STATE"},
    )
    updater = _write(
        directory / "stateful_updater.onnx",
        {**ENCODER_STATES, "state_in": (FLOAT, ["B", F]), "token": (INT32, ["B"])},
        {"state_out": (FLOAT, ["B", F])},
        [SUM, _node("Add", ["state_in", "sum"], "state_and_sum"), *_token_nodes("state_and_sum")],
        {"state_in": "STATE", "state_out": "STATE"},
    )
    scorer = _write(
        directory / "stateful_scorer.onnx",
        {"state_in": (FLOAT, ["B", F])},
        {"scores": (FLOAT, ["B", F])},
        [_node("Identity", ["state_in"], "scores")],
        {"state_in": "STATE"},
    )
    return {
        "type": "stateful-onnx",
        **_config("state-initializer-model", initializer, encoder_states="encoder_states"),
        **_config("state-updater-model", updater, encoder_states="encoder_states", token="token"),
        **_config("scorer-model", scorer, scores="scores"),
    }


def stateful_transducer(directory: Path) -> dict:
    """The state is the sum of all tokens. scores = input_feature + state"""
    initializer = _write(
        directory / "transducer_initializer.onnx",
        {},
        {"state_out": (FLOAT, [1, F])},
        [_node("Constant", [], "state_out", value=helper.make_tensor("zeros", FLOAT, [1, F], [0.0] * F))],
        {"state_out": "STATE"},
    )
    updater = _write(
        directory / "transducer_updater.onnx",
        {"state_in": (FLOAT, ["B", F]), "token": (INT32, ["B"])},
        {"state_out": (FLOAT, ["B", F])},
        _token_nodes("state_in"),
        {"state_in": "STATE", "state_out": "STATE"},
    )
    scorer = _write(
        directory / "transducer_scorer.onnx",
        {"input_feature": (FLOAT, [1, F]), "state_in": (FLOAT, ["B", F])},
        {"scores": (FLOAT, ["B", F])},
        [_node("Add", ["input_feature", "state_in"], "scores")],
        {"state_in": "STATE"},
    )
    return {
        "type": "stateful-transducer-onnx",
        **_config("state-initializer-model", initializer),
        **_config("state-updater-model", updater, token="token"),
        **_config("scorer-model", scorer, input_feature="input_feature", scores="scores"),
    }


def _step_model(path: Path, encoder_states: bool) -> str:
    """The state is the sum of all tokens. scores = state, plus `sum` with `encoder_states`"""
    nodes = [_to_float("token", "token_f"), _node("Add", ["state_in", "token_f"], "state_out")]
    if encoder_states:
        nodes += [SUM, _node("Add", ["state_out", "sum"], "scores_2d")]
    else:
        nodes += [_node("Identity", ["state_out"], "scores_2d")]
    return _write(
        path,
        {
            **(ENCODER_STATES if encoder_states else {}),
            "token": (INT32, ["B", 1]),
            "token_length": (INT32, ["B"]),
            "state_in": (FLOAT, ["B", F]),
        },
        {"scores": (FLOAT, ["B", 1, F]), "state_out": (FLOAT, ["B", F])},
        [*nodes, _node("Unsqueeze", ["scores_2d", "axis_1"], "scores")],
        {"STATE_state_in": "state_out"},
    )


def state_managed(directory: Path) -> dict:
    """The state is the sum of all tokens. scores = sum + state"""
    path = _step_model(directory / "state_managed.onnx", encoder_states=True)
    return {
        "type": "state-managed-onnx",
        "state-manager.type": "lstm",
        "start-labels": "0",
        **_config("onnx-model", path, encoder_states="encoder_states", token="token", token_length="token_length", scores="scores"),
    }


def prefix_speech_lm(directory: Path) -> dict:
    """The initial scores and state are `sum`, each token adds its index. scores = state"""
    initializer = _write(
        directory / "prefix_initializer.onnx",
        ENCODER_STATES,
        {"scores": (FLOAT, [1, F]), "state_out": (FLOAT, [1, F])},
        [SUM, _node("Identity", ["sum"], "scores"), _node("Identity", ["sum"], "state_out")],
    )
    step = _step_model(directory / "prefix_step.onnx", encoder_states=False)
    return {
        "type": "prefix-speech-lm-onnx",
        "state-manager.type": "lstm",
        **_config("initializer-model", initializer, encoder_states="encoder_states", scores="scores"),
        **_config("step-model", step, token="token", token_length="token_length", scores="scores"),
    }


def encoder(directory: Path) -> dict:
    """scores = frame + sum over all frames of the session"""
    path = _write(
        directory / "encoder.onnx",
        {"features": (FLOAT, [1, "T", F])},
        {"outputs": (FLOAT, [1, "T", F])},
        [_node("ReduceSum", ["features", "axis_1"], "sum", keepdims=1), _node("Add", ["features", "sum"], "outputs")],
    )
    return {
        "type": "encoder-only",
        "encoder.type": "onnx",
        **_config("encoder.onnx-model", path, features="features", outputs="outputs"),
    }


def chunked_encoder(directory: Path) -> dict:
    """Same with sessions of one frame and one frame of (zero-padded) context on both sides"""
    return {
        **encoder(directory),
        "encoder.type": "chunked-onnx",
        "encoder.chunk-size": "1",
        "encoder.step-size": "1",
        "encoder.left-padding": "1",
        "encoder.right-padding": "1",
        "encoder.input-step-size": "1",
        "encoder.inputs-per-output": "1",
        "encoder.zero-padding": "true",
        "encoder.window-type": "none",
    }


def interpolating_chunked_encoder(directory: Path) -> dict:
    """Same with averaged sessions of two frames without context, shifted by one frame"""
    return {
        **chunked_encoder(directory),
        "encoder.chunk-size": "2",
        "encoder.left-padding": "0",
        "encoder.right-padding": "0",
        "encoder.zero-padding": "false",
        "encoder.interpolation-mode": "linear",
    }


def write_models(kind: str, directory: str) -> dict:
    return globals()[kind](Path(directory))
