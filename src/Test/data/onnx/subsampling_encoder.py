"""
Writes an ONNX encoder for the ChunkedOnnxEncoder tests, which shows which input features each output saw.

Input `features` [B, T, 1], output `outputs` [B, T', 3]: output t is (features[t * step], features[0], features[T - 1]),
i.e. the feature it picks and the first and last feature of the session.

With `trailing_output`, one more output (-1, features[0], features[T - 1]) is appended, like an encoder that computes an
output from its internal padding past the last feature.

With `stateful`, the model has the state `input_states_mhsa` [B, T'', 1] -> `output_states_mhsa`, which holds the features
of all sessions so far, and every output gets the state length T'' as fourth value. The name contains "mhsa" so that
`Onnx::ConformerStateManager` trims the state on its time axis; that state manager also feeds `<state>:size1`.

Usage: python3 subsampling_encoder.py <output.onnx> <step> <trailing_output: 0|1> <stateful: 0|1>
"""

import sys

import onnx
from onnx import TensorProto, helper


def write_model(path: str, step: int, trailing_output: bool, stateful: bool) -> None:
    def const(name, values, data_type=TensorProto.INT64):
        return helper.make_node("Constant", [], [name], value=helper.make_tensor(name, data_type, [len(values)], values))

    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["B", "T", 1])]
    outputs = []
    nodes = [
        const("axis_time", [1]),
        const("zero", [0]),
        const("one", [1]),
        const("minus_one", [-1]),
        const("end", [sys.maxsize]),
        const("step", [step]),
        helper.make_node("Slice", ["features", "zero", "end", "axis_time", "step"], ["picked"]),
        helper.make_node("Slice", ["features", "zero", "one", "axis_time"], ["first"]),
        helper.make_node("Slice", ["features", "minus_one", "end", "axis_time"], ["last"]),
    ]
    if trailing_output:
        nodes += [
            const("zero_f", [0.0], TensorProto.FLOAT),
            const("minus_one_f", [-1.0], TensorProto.FLOAT),
            helper.make_node("Mul", ["first", "zero_f"], ["zeros"]),
            helper.make_node("Add", ["zeros", "minus_one_f"], ["trailing"]),
            helper.make_node("Concat", ["picked", "trailing"], ["positions"], axis=1),
        ]
    else:
        nodes.append(helper.make_node("Identity", ["picked"], ["positions"]))
    nodes += [
        helper.make_node("Shape", ["positions"], ["positions_shape"]),
        helper.make_node("Expand", ["first", "positions_shape"], ["first_expanded"]),
        helper.make_node("Expand", ["last", "positions_shape"], ["last_expanded"]),
    ]
    reported = ["positions", "first_expanded", "last_expanded"]

    if stateful:
        inputs += [
            helper.make_tensor_value_info("input_states_mhsa", TensorProto.FLOAT, ["B", "S", 1]),
            helper.make_tensor_value_info("input_states_mhsa:size1", TensorProto.INT32, [1]),
        ]
        outputs.append(helper.make_tensor_value_info("output_states_mhsa", TensorProto.FLOAT, ["B", "S_out", 1]))
        nodes += [
            helper.make_node("Concat", ["input_states_mhsa", "features"], ["output_states_mhsa"], axis=1),
            const("two", [2]),
            helper.make_node("Shape", ["input_states_mhsa"], ["state_shape"]),
            helper.make_node("Slice", ["state_shape", "one", "two"], ["state_length"]),
            helper.make_node("Cast", ["state_length"], ["state_length_f"], to=TensorProto.FLOAT),
            helper.make_node("Expand", ["state_length_f", "positions_shape"], ["state_length_expanded"]),
        ]
        reported.append("state_length_expanded")

    nodes.append(helper.make_node("Concat", reported, ["outputs"], axis=2))
    outputs.insert(0, helper.make_tensor_value_info("outputs", TensorProto.FLOAT, ["B", "T_out", len(reported)]))

    graph = helper.make_graph(nodes, "subsampling_encoder", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if stateful:
        # Default `state-prefix` of Onnx::Session
        helper.set_model_props(model, {"STATE_input_states_mhsa": "output_states_mhsa"})
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    write_model(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1")
