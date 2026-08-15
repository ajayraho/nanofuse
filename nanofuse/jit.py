"""The actual product API: `@nanofuse.jit.compile` traces a function written
with nanofuse ops ONCE per input shape, fuses + codegens the fusible part,
and caches everything. Repeat calls skip graph construction and fusion
analysis entirely -- only the compiled kernel (plus any unfused ops, like a
matmul) runs. This is the real "trace once, run fast forever" story; the
`compile_fused`/`realize_compiled` functions in codegen.py still redo the
fusion analysis on every call, which is fine for one-off use but isn't what
you'd want in a hot loop.
"""
import builtins
import numpy as np
from .core import LazyTensor, topo_sort
from .fusion import count_consumers, build_fused_expr
from .codegen import codegen as _codegen_source


class CompiledFunction:
    def __init__(self, fn):
        self.fn = fn
        self._traced = False
        self._placeholders = None
        self._root = None
        self._kernel_fn = None
        self._ordered = None
        self._placeholder_index = None
        self._input_shapes = None
        self.src = None
        self.trace_count = 0
        self.call_count = 0

    def _trace(self, arrays):
        shapes = tuple(a.shape for a in arrays)
        self._placeholders = [LazyTensor.from_numpy(np.zeros(s, dtype=np.float32)) for s in shapes]
        self._root = self.fn(*self._placeholders)

        counts = count_consumers(self._root)
        expr, boundary_tensors = build_fused_expr(self._root, counts, self._root.id)
        ordered = sorted(boundary_tensors, key=lambda t: t.id)

        src, ordered = _codegen_source(expr, boundary_tensors)
        namespace = {"np": np}
        builtins.exec(builtins.compile(src, "<nanofuse_jit_kernel>", "exec"), namespace)

        self._kernel_fn = namespace["_fused_kernel"]
        self._ordered = ordered
        self.src = src

        placeholder_ids = {id(p): i for i, p in enumerate(self._placeholders)}
        self._placeholder_index = [placeholder_ids.get(id(t)) for t in ordered]
        self._input_shapes = shapes
        self._traced = True
        self.trace_count += 1

    def __call__(self, *arrays):
        shapes = tuple(a.shape for a in arrays)
        if not self._traced or shapes != self._input_shapes:
            self._trace(arrays)

        for p, a in zip(self._placeholders, arrays):
            p._data = a

        placeholder_id_set = {id(p) for p in self._placeholders}
        for node in topo_sort(self._root):
            if id(node) not in placeholder_id_set:
                node._data = None

        for t, idx in zip(self._ordered, self._placeholder_index):
            if idx is None:
                t.realize()   # e.g. a matmul feeding the fused chain -- not itself fused

        args = [arrays[idx] if idx is not None else t._data
                for t, idx in zip(self._ordered, self._placeholder_index)]
        self.call_count += 1
        return self._kernel_fn(*args)


def compile(fn):
    """Decorator. `fn` should be written using nanofuse LazyTensor ops and
    take/return LazyTensors, e.g.:

        @nanofuse.jit.compile
        def forward(x, w, b):
            return (x.matmul(w) + b).relu()

    Call the result with real NumPy arrays -- the first call per input shape
    traces and compiles; every subsequent call with the same shapes reuses
    the compiled kernel with zero graph-construction overhead."""
    return CompiledFunction(fn)
