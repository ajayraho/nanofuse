"""`@nanofuse.jit.compile`: trace a function written with nanofuse ops once per
input-shape signature, partition + compile it, and cache the plan.

Per call, after the first for a given set of shapes: no graph construction,
no topological sort, no fusion analysis -- only the compiled kernels of the
cached plan run, in order (plus non-fusible ops such as matmul). What that
saves is a fixed Python overhead per call (tens to hundreds of microseconds),
so the relative win is large for small arrays and negligible for large ones;
see bench_jit.py.
"""
import numpy as np
from .core import LazyTensor, Op, _execute_node
from .fusion import partition
from .codegen import get_python_kernel


class _Trace:
    def __init__(self, fn, shapes):
        self.placeholders = [LazyTensor.from_numpy(np.zeros(s, dtype=np.float32)) for s in shapes]
        root = fn(*self.placeholders)
        if not isinstance(root, LazyTensor):
            raise TypeError(f"jit-compiled function must return a LazyTensor, got {type(root).__name__}")
        self.root = root
        # Leaves created inside `fn` (constants such as np.ones(...)) keep the
        # data they were built with; only group outputs are recomputed per call.
        self.steps = []
        for g in partition(root):
            fn_kernel = get_python_kernel(g.key)[0] if g.expr is not None else None
            self.steps.append((g, fn_kernel))
        self.src = [get_python_kernel(g.key)[1] for g, k in self.steps if k is not None]

    def run(self, arrays):
        for p, a in zip(self.placeholders, arrays):
            p._data = a
        for g, kernel in self.steps:
            if kernel is not None:
                g.root._data = kernel(*[t._data for t in g.leaves])
            else:
                g.root._data = _execute_node(g.root)
        result = self.root._data
        # Release this call's intermediates and inputs so they aren't pinned
        # until the next call. Placeholders keep their (zero) shape metadata.
        for g, _ in self.steps:
            g.root._data = None
        for p in self.placeholders:
            p._data = None
        return result


class CompiledFunction:
    def __init__(self, fn):
        self.fn = fn
        self._traces = {}       # input shapes -> _Trace
        self.trace_count = 0
        self.call_count = 0

    @property
    def src(self):
        """Generated kernel source(s) of the most recent trace (joined)."""
        if not self._traces:
            return None
        return "\n".join(list(self._traces.values())[-1].src)

    def __call__(self, *arrays):
        arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
        shapes = tuple(a.shape for a in arrays)
        trace = self._traces.get(shapes)
        if trace is None:
            trace = self._traces[shapes] = _Trace(self.fn, shapes)
            self.trace_count += 1
        self.call_count += 1
        if trace.root.op == Op.LEAF:          # fn returned an input or a constant
            idx = next((i for i, p in enumerate(trace.placeholders) if p is trace.root), None)
            return arrays[idx] if idx is not None else trace.root._data
        return trace.run(arrays)


def compile(fn):
    """Decorator. `fn` is written with nanofuse LazyTensor ops, e.g.:

        @nanofuse.jit.compile
        def forward(x, w, b):
            return (x.matmul(w) + b).relu()

    Call the result with NumPy arrays (converted to contiguous float32). The
    first call per input-shape signature traces and compiles; later calls with
    the same shapes reuse the cached plan. Returns a NumPy array."""
    return CompiledFunction(fn)
