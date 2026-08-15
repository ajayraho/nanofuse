"""nanofuse -- a small, real tensor graph compiler.

Lazy graph capture -> operator fusion -> real codegen -> tiled/budgeted execution
-> a JIT decorator that traces once and reuses the compiled kernel.
"""
from .core import LazyTensor, Op, topo_sort
from .fusion import is_elementwise, count_consumers, build_fused_expr, realize_fused
from .codegen import compile_fused, realize_compiled
from .tiling import realize_fused_tiled, realize_compiled_tiled
from .backends import (Backend, NumpyBackend, LoopBackend, BudgetedBackend,
                        realize_backend, realize_fused_backend)
from . import jit

__all__ = [
    "LazyTensor", "Op", "topo_sort",
    "is_elementwise", "count_consumers", "build_fused_expr", "realize_fused",
    "compile_fused", "realize_compiled",
    "realize_fused_tiled", "realize_compiled_tiled",
    "Backend", "NumpyBackend", "LoopBackend", "BudgetedBackend",
    "realize_backend", "realize_fused_backend",
    "jit",
]
