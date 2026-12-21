"""FP32 chunkwise Gated DeltaNet for static RK1828 ONNX export."""

from dataclasses import dataclass

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WIDTHS = (8, 16, 32, 64)


@dataclass(frozen=True)
class DeltaGeometry:
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int

    def __post_init__(self):
        if min(self.key_heads, self.value_heads, self.key_dim, self.value_dim) < 1:
            raise ValueError("DeltaNet head counts and widths must be positive")
        if self.value_heads % self.key_heads:
            raise ValueError("Expected an integral number of value heads per key head")

    @property
    def state_shape(self) -> tuple[int, int]:
        return self.value_heads * self.key_dim, self.value_dim


class DeltaGraph:
    """Accumulate one static graph, including optional model-specific front and tail nodes."""

    def __init__(self, width: int, shape: DeltaGeometry):
        if width not in WIDTHS:
            raise ValueError(f"Expected a chunk width in {WIDTHS}")
        self.width = width
        self.shape = shape
        self.nodes = []
        self.constants = []
        self.inputs = []
        self.outputs = []

    def input(self, name, *shape):
        self.inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        return name

    def output(self, name, *shape):
        self.outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        return name

    def constant(self, value, dtype=np.float32):
        name = f"c{len(self.constants)}"
        self.constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *args, output=None, **attributes):
        name = output or f"n{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, args, [name], name=name, **attributes))
        return name

    def reshape(self, value, shape, output=None):
        return self.op("Reshape", value, self.constant(shape, np.int64), output=output)

    def matmul(self, left, right):
        return self.op("MatMul", left, right)

    def multiply(self, left, right):
        return self.op("Mul", left, right)

    def add(self, left, right):
        return self.op("Add", left, right)

    def model(self):
        graph = helper.make_graph(self.nodes, "parallel", self.inputs, self.outputs, self.constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
        onnx.checker.check_model(model, full_check=True)
        return model

    def _transport(self, decay, eye):
        # Entry (i, j) transports the update at j through decays j+1 ... i.
        # Products avoid division by small or zero cumulative decays.
        step = self.multiply(decay, self.constant(np.eye(self.width, k=-1)[None]))
        transport = self.add(step, self.constant(eye))
        for _ in range(self.width.bit_length() - 2):
            step = self.matmul(step, step)
            transport = self.add(transport, self.matmul(step, transport))
        return transport

    def _solve(self, lower, rhs, eye):
        # Invert I - lower by joining adjacent diagonal blocks. Only the lower-left
        # coupling is new at each level. Its contribution has a positive sign here
        # because the matrix being inverted contains the negative of that coupling.
        row, col = np.indices((self.width, self.width))
        for level in range(self.width.bit_length() - 1):
            size = 1 << level
            mask = (row // size % 2 == 1) & (row // size == col // size + 1)
            link = self.multiply(lower, self.constant(mask[None]))
            if level == 0:
                inverse = self.add(link, self.constant(eye))
            else:
                joined = self.matmul(self.matmul(inverse, link), inverse)
                inverse = self.add(inverse, joined)
        return self.matmul(inverse, rhs)

    def solve(self, beta, decay, key, query, value, state):
        """Inputs are token-major. Keys are normalized and queries also include head scaling."""
        width = self.width
        shape = self.shape
        op, reshape, constant = self.op, self.reshape, self.constant
        add, multiply, matmul = self.add, self.multiply, self.matmul

        def by_head(tensor, heads):
            return op("Transpose", reshape(tensor, [width, heads, -1]), perm=[1, 0, 2])

        beta = by_head(beta, shape.value_heads)
        decay = by_head(decay, shape.value_heads)
        key = by_head(key, shape.key_heads)
        query = by_head(query, shape.key_heads)
        value = by_head(value, shape.value_heads)
        if shape.key_heads != shape.value_heads:
            # Contiguous groups share Q and K. Each V retains its own gates and state.
            group_size = shape.value_heads // shape.key_heads
            indices = constant(np.arange(shape.value_heads) // group_size, np.int64)
            key = op("Gather", key, indices, axis=0)
            query = op("Gather", query, indices, axis=0)
        state = reshape(state, [shape.value_heads, shape.key_dim, shape.value_dim])
        eye = np.eye(width, dtype=np.float32)[None]
        transport = self._transport(decay, eye)
        prefix = matmul(transport, multiply(decay, constant(eye[:, :, :1])))
        last = op("ReduceSum", multiply(transport, constant(eye[:, :, -1:])), axes=[1], keepdims=1)
        key_t = op("Transpose", key, perm=[0, 2, 1])
        lower = multiply(
            multiply(beta, matmul(key, key_t)),
            multiply(transport, constant(-np.tril(np.ones_like(eye), -1))),
        )
        rhs = multiply(beta, op("Sub", value, multiply(prefix, matmul(key, state))))
        update = self._solve(lower, rhs, eye)
        result = add(
            multiply(prefix, matmul(query, state)),
            matmul(multiply(matmul(query, key_t), transport), update),
        )
        final = add(
            multiply(matmul(last, multiply(decay, constant(eye[:, :, :1]))), state),
            matmul(multiply(key_t, last), update),
        )
        return op("Transpose", result, perm=[1, 0, 2]), final
