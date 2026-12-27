"""
Generates the models for the Onnx_SharedInitializers unit test. Needs onnx and onnxruntime. Run from this directory:

    python3 generate.py

Each model computes Y = sum_k X @ W_k for X of shape [1, 4] and 4x4 float weights W_k.
weights.bin holds W1 (offset 0), W2 (offset 64) and W3 (offset 136, not 64-byte aligned).
other_weights.bin holds a copy of W1. d.onnx refers to weights.bin by another path.
embedded_with_location.onnx stores W1 in the model, but still names an external file, which doesn't exist.
embedded.ort is embedded.onnx in ORT format.
"""

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper

W1 = np.arange(16, dtype=np.float32).reshape(4, 4)
W2 = W1 + 100
W3 = W1 + 1000

W1_OFFSET = 0
W2_OFFSET = 64
W3_OFFSET = 136


def write_weights():
    data = bytearray(W3_OFFSET + W3.nbytes)
    for weight, offset in [(W1, W1_OFFSET), (W2, W2_OFFSET), (W3, W3_OFFSET)]:
        data[offset : offset + weight.nbytes] = weight.tobytes()
    with open("weights.bin", "wb") as f:
        f.write(data)
    with open("other_weights.bin", "wb") as f:
        f.write(W1.tobytes())


def external_tensor(name, location, offset):
    tensor = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=[4, 4])
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in [("location", location), ("offset", str(offset)), ("length", str(W1.nbytes))]:
        entry = tensor.external_data.add()
        entry.key = key
        entry.value = value
    return tensor


def write_model(file_name, initializers):
    nodes = [helper.make_node("MatMul", ["X", tensor.name], [f"P{k}"]) for k, tensor in enumerate(initializers)]
    nodes.append(helper.make_node("Sum", [f"P{k}" for k in range(len(initializers))], ["Y"]))
    graph = helper.make_graph(
        nodes,
        file_name,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    with open(file_name, "wb") as f:
        f.write(model.SerializeToString())


def write_ort_model(file_name, onnx_file_name):
    options = onnxruntime.SessionOptions()
    # No optimizations specific to the hardware
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = file_name
    options.add_session_config_entry("session.save_model_format", "ORT")
    onnxruntime.InferenceSession(onnx_file_name, options, providers=["CPUExecutionProvider"])


write_weights()
# Initializer names differ between the models, sharing must not depend on them
write_model("a.onnx", [external_tensor("a.w1", "weights.bin", W1_OFFSET), external_tensor("a.w2", "weights.bin", W2_OFFSET)])
write_model("b.onnx", [external_tensor("b.w1", "weights.bin", W1_OFFSET), external_tensor("b.w3", "weights.bin", W3_OFFSET)])
write_model("c.onnx", [external_tensor("c.w1", "other_weights.bin", 0)])
write_model("d.onnx", [external_tensor("d.w1", "./weights.bin", W1_OFFSET)])
write_model("embedded.onnx", [onnx.numpy_helper.from_array(W1, "embedded.w1")])

# The data location is not EXTERNAL, so the entry has to be ignored
embedded_with_location = onnx.numpy_helper.from_array(W1, "embedded.w1")
entry = embedded_with_location.external_data.add()
entry.key = "location"
entry.value = "missing.bin"
write_model("embedded_with_location.onnx", [embedded_with_location])
write_ort_model("embedded.ort", "embedded.onnx")
