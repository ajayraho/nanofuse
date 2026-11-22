"""nanofuse -- a small tensor graph compiler.

Lazy graph capture -> graph partitioning + operator fusion -> code generation
(Python, or C++/OpenMP) -> optional tiled/budgeted execution -> a JIT
decorator that traces once per input-shape signature and reuses the plan.
"""
from .core import LazyTensor, Op, topo_sort
from .fusion import (is_elementwise, count_consumers, build_fused_expr, canonicalize,
                     partition, FusedGroup, realize_fused, MAX_FUSED_DEPTH)
from .codegen import compile_fused, realize_compiled, kernel_sources
from .tiling import realize_fused_tiled, realize_compiled_tiled
from .backends import (Backend, NumpyBackend, LoopBackend, BudgetedBackend,
                       realize_backend, realize_fused_backend)
from . import jit

__version__ = "0.2.0"

__all__ = [
    "LazyTensor", "Op", "topo_sort",
    "is_elementwise", "count_consumers", "build_fused_expr", "canonicalize",
    "partition", "FusedGroup", "realize_fused", "MAX_FUSED_DEPTH",
    "compile_fused", "realize_compiled", "kernel_sources",
    "realize_fused_tiled", "realize_compiled_tiled",
    "Backend", "NumpyBackend", "LoopBackend", "BudgetedBackend",
    "realize_backend", "realize_fused_backend",
    "jit",
]
