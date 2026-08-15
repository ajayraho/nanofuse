"""Swappable backends -- the same graph and fusion logic can run against a
vectorized NumPy backend or a deliberately non-vectorized Python-loop backend
(standing in for hardware with no vector unit), plus a budget-enforcing
wrapper used to prove tiling is necessary, not just faster."""
import numpy as np
from .core import Op, topo_sort


class Backend:
    def add(self, a, b): raise NotImplementedError
    def mul(self, a, b): raise NotImplementedError
    def relu(self, a): raise NotImplementedError
    def matmul(self, a, b): raise NotImplementedError


class NumpyBackend(Backend):
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def relu(self, a): return np.maximum(a, 0)
    def matmul(self, a, b): return a @ b


class LoopBackend(Backend):
    """No vectorization: every array op is an explicit Python for-loop."""
    def add(self, a, b):
        out = np.empty_like(a)
        fa, fb, fo = a.ravel(), b.ravel(), out.ravel()
        for i in range(fa.size):
            fo[i] = fa[i] + fb[i]
        return out

    def mul(self, a, b):
        out = np.empty_like(a)
        fa, fb, fo = a.ravel(), b.ravel(), out.ravel()
        for i in range(fa.size):
            fo[i] = fa[i] * fb[i]
        return out

    def relu(self, a):
        out = np.empty_like(a)
        fa, fo = a.ravel(), out.ravel()
        for i in range(fa.size):
            fo[i] = fa[i] if fa[i] > 0 else 0.0
        return out

    def matmul(self, a, b):
        return a @ b


class BudgetedBackend(Backend):
    """Wraps another backend but enforces a hard ceiling on how many elements
    any single array touched by an op may have -- simulating a fixed on-chip
    memory budget. Raises MemoryError instead of silently materializing
    something that wouldn't fit on real hardware."""
    def __init__(self, inner, max_elements):
        self.inner = inner
        self.max_elements = max_elements

    def _check(self, *arrays):
        for arr in arrays:
            if arr.size > self.max_elements:
                raise MemoryError(
                    f"array of {arr.size:,} elements exceeds budget of "
                    f"{self.max_elements:,} elements -- would not fit in the "
                    f"simulated on-chip memory tier"
                )

    def add(self, a, b):
        self._check(a, b); out = self.inner.add(a, b); self._check(out); return out

    def mul(self, a, b):
        self._check(a, b); out = self.inner.mul(a, b); self._check(out); return out

    def relu(self, a):
        self._check(a); out = self.inner.relu(a); self._check(out); return out

    def matmul(self, a, b):
        self._check(a, b); out = self.inner.matmul(a, b); self._check(out); return out


def _execute_node_backend(node, backend):
    if node.op == Op.LEAF:
        return node._data
    ins = [inp._data for inp in node.inputs]
    if node.op == Op.ADD: return backend.add(ins[0], ins[1])
    if node.op == Op.MUL: return backend.mul(ins[0], ins[1])
    if node.op == Op.RELU: return backend.relu(ins[0])
    if node.op == Op.MATMUL: return backend.matmul(ins[0], ins[1])
    raise ValueError(f"unknown op {node.op}")


def realize_backend(root, backend):
    if root._data is not None:
        return root._data
    for node in topo_sort(root):
        if node._data is None:
            node._data = _execute_node_backend(node, backend)
    return root._data


def _eval_expr_backend(expr, backend):
    """Same as fusion.eval_expr, but dispatches through a Backend instead of
    raw numpy -- so budget checks (or any other backend policy) actually run."""
    from .fusion import eval_expr  # local import to avoid a circular import at module load
    tag = expr[0]
    if tag == 'leaf':
        return expr[1]._data
    if tag == 'add':
        return backend.add(_eval_expr_backend(expr[1], backend), _eval_expr_backend(expr[2], backend))
    if tag == 'mul':
        return backend.mul(_eval_expr_backend(expr[1], backend), _eval_expr_backend(expr[2], backend))
    if tag == 'relu':
        return backend.relu(_eval_expr_backend(expr[1], backend))
    raise ValueError(f"unknown expr tag {tag}")


def realize_fused_backend(root, backend):
    """Fused (untiled) execution, but routed through `backend` -- so a
    BudgetedBackend correctly raises MemoryError here too, since this still
    builds one full-size array per elementwise op internally."""
    from .fusion import count_consumers, build_fused_expr
    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    for t in boundary_tensors:
        realize_backend(t, backend)
    result = _eval_expr_backend(expr, backend)
    root._data = result
    return result
