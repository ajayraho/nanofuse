"""Lazy tensor graph: operators build a DAG instead of computing immediately."""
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

    def __add__(self, other):
        other = other if isinstance(other, LazyTensor) else LazyTensor.from_numpy(other)
        return LazyTensor(Op.ADD, inputs=[self, other], shape=self.shape)

    def __mul__(self, other):
        other = other if isinstance(other, LazyTensor) else LazyTensor.from_numpy(other)
        return LazyTensor(Op.MUL, inputs=[self, other], shape=self.shape)

    def relu(self):
        return LazyTensor(Op.RELU, inputs=[self], shape=self.shape)

    def matmul(self, other):
        other = other if isinstance(other, LazyTensor) else LazyTensor.from_numpy(other)
        out_shape = (self.shape[0], other.shape[1])
        return LazyTensor(Op.MATMUL, inputs=[self, other], shape=out_shape)

    def realize(self):
        if self._data is not None:
            return self._data
        for node in topo_sort(self):
            if node._data is None:
                node._data = _execute_node(node)
        return self._data

    def numpy(self):
        return self.realize()

    def __repr__(self):
        return f"LazyTensor(op={self.op.name}, shape={self.shape}, realized={self.is_realized()})"


def topo_sort(root):
    visited, order = set(), []
    def visit(n):
        if n.id in visited:
            return
        visited.add(n.id)
        for inp in n.inputs:
            visit(inp)
        order.append(n)
    visit(root)
    return order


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
