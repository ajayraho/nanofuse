"""Real code generation: turn a fused expression tree into an actual Python
function, compiled once via compile()/exec() and cached -- instead of
interpreting the tree node-by-node on every call.

This is the difference between an *optimizer* (rewrites the plan) and a
*compiler* (produces a new, standalone executable artifact from the plan).
The earlier `realize_fused` interprets the tree every call; this module
generates source once, compiles it once, and reuses the compiled function.
"""
import numpy as np
from .fusion import count_consumers, build_fused_expr

_KERNEL_CACHE = {}


def _emit(expr, var_names):
    tag = expr[0]
    if tag == 'leaf':
        return var_names[expr[1].id]
    if tag == 'add':
        return f"({_emit(expr[1], var_names)} + {_emit(expr[2], var_names)})"
    if tag == 'mul':
        return f"({_emit(expr[1], var_names)} * {_emit(expr[2], var_names)})"
    if tag == 'relu':
        return f"np.maximum({_emit(expr[1], var_names)}, 0)"
    raise ValueError(f"unknown expr tag {tag}")


def _expr_shape_key(expr):
    """A structural fingerprint of the expr tree (ignores which specific
    tensor objects are at the leaves, only the shape of the computation) --
    used to decide whether a previously compiled kernel can be reused."""
    tag = expr[0]
    if tag == 'leaf':
        return ('leaf',)
    if tag in ('add', 'mul'):
        return (tag, _expr_shape_key(expr[1]), _expr_shape_key(expr[2]))
    if tag == 'relu':
        return (tag, _expr_shape_key(expr[1]))
    raise ValueError(f"unknown expr tag {tag}")


def codegen(expr, boundary_tensors):
    """Generate Python source for `expr`. Returns (source, ordered_boundary_tensors)."""
    ordered = sorted(boundary_tensors, key=lambda t: t.id)
    var_names = {t.id: f"v{i}" for i, t in enumerate(ordered)}
    body = _emit(expr, var_names)
    params = ", ".join(var_names[t.id] for t in ordered)
    src = f"def _fused_kernel({params}):\n    return {body}\n"
    return src, ordered


def compile_fused(root, use_cache=True):
    """Build the fused expression for `root`, generate source for it, and
    compile that source into a real callable via compile()/exec(). Identical
    expression shapes reuse the cached compiled function instead of
    recompiling. Returns (fn, ordered_boundary_tensors, source)."""
    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    ordered = sorted(boundary_tensors, key=lambda t: t.id)

    key = _expr_shape_key(expr)
    if use_cache and key in _KERNEL_CACHE:
        fn, src = _KERNEL_CACHE[key]
        return fn, ordered, src

    src, ordered = codegen(expr, boundary_tensors)
    namespace = {"np": np}
    exec(compile(src, "<nanofuse_fused_kernel>", "exec"), namespace)
    fn = namespace["_fused_kernel"]

    if use_cache:
        _KERNEL_CACHE[key] = (fn, src)
    return fn, ordered, src


def realize_compiled(root, use_cache=True):
    """Compile (or reuse a cached compiled kernel for) the fused expression
    rooted at `root`, then run it once on the real data."""
    fn, ordered, src = compile_fused(root, use_cache=use_cache)
    for t in ordered:
        t.realize()
    args = [t._data for t in ordered]
    result = fn(*args)
    root._data = result
    return result


def cache_size():
    return len(_KERNEL_CACHE)


def clear_cache():
    _KERNEL_CACHE.clear()
