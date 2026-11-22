"""Lazy tensor graph: operators build a DAG instead of computing immediately."""
import numbers

import numpy as np
from enum import Enum, auto


class Op(Enum):
    LEAF = auto()
    ADD = auto()
    MUL = auto()
    RELU = auto()
    MATMUL = auto()


class LazyTensor:
    _uid_counter = 0

    def __init__(self, op, inputs=None, data=None, shape=None):
        self.op = op
        self.inputs = inputs or []
        self._data = data
        self.shape = shape if shape is not None else (data.shape if data is not None else None)
        self.id = LazyTensor._uid_counter
        LazyTensor._uid_counter += 1

    @classmethod
    def from_numpy(cls, arr):
        arr = np.asarray(arr, dtype=np.float32)
        return cls(Op.LEAF, data=arr, shape=arr.shape)

    def is_realized(self):
        return self._data is not None

    # ------------------------------------------------------------ operators --
    def _coerce_elementwise_operand(self, other, op_name):
        """Turn `other` into a LazyTensor with exactly self.shape.

        Broadcasting is deliberately NOT supported: every backend (in particular
        the generated C++ loop, which indexes every input with the same flat
        index) assumes all operands have identical shapes. A Python scalar is
        the one convenience allowed -- it is expanded to a full array, so the
        no-broadcasting invariant still holds downstream."""
        if isinstance(other, numbers.Number):
            return LazyTensor.from_numpy(np.full(self.shape, other, dtype=np.float32))
        if not isinstance(other, LazyTensor):
            other = LazyTensor.from_numpy(other)
        if other.shape != self.shape:
            raise ValueError(
                f"{op_name}: shape mismatch {self.shape} vs {other.shape} "
                f"(broadcasting is not supported; operands must have identical shapes)"
            )
        return other

    def __add__(self, other):
        other = self._coerce_elementwise_operand(other, "add")
        return LazyTensor(Op.ADD, inputs=[self, other], shape=self.shape)

    def __mul__(self, other):
        other = self._coerce_elementwise_operand(other, "mul")
        return LazyTensor(Op.MUL, inputs=[self, other], shape=self.shape)

    # scalar + x and scalar * x (a LazyTensor on the left is handled by __add__/__mul__)
    def __radd__(self, other):
        return self.__add__(other)

    def __rmul__(self, other):
        return self.__mul__(other)

    # Subtraction and negation are expressed with the existing ops, so the
    # fusion pass and both code generators need no new cases.
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        other = self._coerce_elementwise_operand(other, "sub")
        return self + other * -1.0

    def __rsub__(self, other):
        return (-self) + other

    def relu(self):
        return LazyTensor(Op.RELU, inputs=[self], shape=self.shape)

    def matmul(self, other):
        if not isinstance(other, LazyTensor):
            other = LazyTensor.from_numpy(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError(f"matmul: both operands must be 2-D, got {self.shape} and {other.shape}")
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"matmul: inner dimensions differ: {self.shape} @ {other.shape}")
        return LazyTensor(Op.MATMUL, inputs=[self, other], shape=(self.shape[0], other.shape[1]))

    # ----------------------------------------------------------- execution --
    def realize(self):
        """Naive executor: one NumPy call per node, in topological order.

        Intermediates computed by this call are released as soon as their last
        consumer has run, so peak memory is bounded by the live frontier of the
        graph rather than by the whole graph. Nodes that were already realized
        before the call (leaves, or anything the caller realized earlier) are
        never cleared."""
        if self._data is not None:
            return self._data
        return execute_naive(self, _execute_node)

    def numpy(self):
        return self.realize()

    def __repr__(self):
        return f"LazyTensor(op={self.op.name}, shape={self.shape}, realized={self.is_realized()})"


def topo_sort(root):
    """Iterative post-order DFS (no recursion, so graph depth is not limited
    by Python's recursion limit). Inputs always appear before their consumers."""
    visited, order = set(), []
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if node.id in visited:
            continue
        visited.add(node.id)
        stack.append((node, True))
        for inp in reversed(node.inputs):
            if inp.id not in visited:
                stack.append((inp, False))
    return order


def execute_naive(root, execute_node):
    """Shared naive executor (used by LazyTensor.realize and backends.realize_backend).

    `execute_node(node)` must return the node's value from its inputs' `_data`."""
    order = topo_sort(root)
    remaining = {}
    for node in order:
        for inp in node.inputs:
            remaining[inp.id] = remaining.get(inp.id, 0) + 1

    computed_here = set()
    for node in order:
        if node._data is not None:
            continue
        node._data = execute_node(node)
        computed_here.add(node.id)
        for inp in node.inputs:
            remaining[inp.id] -= 1
            if remaining[inp.id] == 0 and inp.id in computed_here and inp is not root:
                inp._data = None   # last consumer done: free the temporary
    return root._data


def _execute_node(node):
    if node.op == Op.LEAF:
        return node._data
    ins = [inp._data for inp in node.inputs]
    if node.op == Op.ADD:
        return ins[0] + ins[1]
    if node.op == Op.MUL:
        return ins[0] * ins[1]
    if node.op == Op.RELU:
        return np.maximum(ins[0], 0)
    if node.op == Op.MATMUL:
        return ins[0] @ ins[1]
    raise ValueError(f"unknown op {node.op}")
