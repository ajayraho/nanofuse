"""Python code generation: turn each fused group into a real Python function,
compiled once via compile()/exec() and cached -- instead of interpreting the
expression tree on every call.

Honest scope: the generated function is still a sequence of NumPy calls,
e.g. `np.maximum((v0 + v1) * v2, 0)`, so NumPy still allocates one temporary
array per op. What codegen removes is the per-call tree walk, not memory
traffic; the C++ backend (cpp_codegen.py) is the one that fuses at the
memory level.

Cache correctness: the source is generated from the group's canonical key
alone (see fusion.canonicalize), never from the tensors themselves. The key
encodes both the computation and which argument feeds which leaf, so equal
keys always mean interchangeable kernels.
"""
import numpy as np
from .fusion import partition, execute_groups, is_elementwise

_KERNEL_CACHE = {}


def _emit(key):
    tag = key[0]
    if tag == 'leaf':
        return f"v{key[1]}"
    if tag == 'add':
        return f"({_emit(key[1])} + {_emit(key[2])})"
    if tag == 'mul':
        return f"({_emit(key[1])} * {_emit(key[2])})"
    if tag == 'relu':
        return f"np.maximum({_emit(key[1])}, 0)"
    raise ValueError(f"unknown expr tag {tag}")


def _n_args(key):
    if key[0] == 'leaf':
        return key[1] + 1
    return max(_n_args(k) for k in key[1:])


def generate_python_source(key):
    params = ", ".join(f"v{i}" for i in range(_n_args(key)))
    return f"def _fused_kernel({params}):\n    return {_emit(key)}\n"


def get_python_kernel(key, use_cache=True):
    """Return (fn, src) for a canonical key, compiling it on a cache miss."""
    if use_cache and key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    src = generate_python_source(key)
    namespace = {"np": np}
    exec(compile(src, "<nanofuse_fused_kernel>", "exec"), namespace)
    entry = (namespace["_fused_kernel"], src)
    if use_cache:
        _KERNEL_CACHE[key] = entry
    return entry


def compile_fused(root, use_cache=True):
    """Compile the fused group whose root is `root` (the final kernel of the
    graph). Returns (fn, ordered_input_tensors, source)."""
    if not is_elementwise(root.op):
        raise ValueError(f"the graph's root op is {root.op.name}, which is not fusible")
    group = partition(root)[-1]
    fn, src = get_python_kernel(group.key, use_cache)
    return fn, group.leaves, src


def kernel_sources(root):
    """Source of every fused kernel the graph needs, in execution order."""
    return [generate_python_source(g.key) for g in partition(root) if g.expr is not None]


def realize_compiled(root, use_cache=True):
    """Run every group of the graph: fused groups through their compiled
    kernel, MATMUL through NumPy."""
    def run(g):
        fn, _ = get_python_kernel(g.key, use_cache)
        return fn(*[t._data for t in g.leaves])
    return execute_groups(root, run)


def cache_size():
    return len(_KERNEL_CACHE)


def clear_cache():
    _KERNEL_CACHE.clear()
