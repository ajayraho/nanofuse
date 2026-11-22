"""Tiled execution: evaluate each fused group on tile_size-element slices of
its output instead of on whole arrays.

What this bounds: the arrays any single operation touches (the input tile
slices and the per-op temporaries) are at most tile_size elements. What it
does NOT bound: the full-size inputs and the output buffer still exist in
memory -- the model is "big arrays live in slow memory, only tiles are
brought into the small fast memory that ops run on". Pass a BudgetedBackend
to `realize_fused_tiled` and that rule is enforced on every op, not assumed.
"""
import numpy as np
from .core import _execute_node
from .fusion import execute_groups
from .codegen import get_python_kernel


def _eval_expr_tile(expr, flat, start, end, backend):
    tag = expr[0]
    if tag == 'leaf':
        return flat[expr[1].id][start:end]
    if tag == 'relu':
        x = _eval_expr_tile(expr[1], flat, start, end, backend)
        return backend.relu(x) if backend else np.maximum(x, 0)
    a = _eval_expr_tile(expr[1], flat, start, end, backend)
    b = _eval_expr_tile(expr[2], flat, start, end, backend)
    if tag == 'add':
        return backend.add(a, b) if backend else a + b
    if tag == 'mul':
        return backend.mul(a, b) if backend else a * b
    raise ValueError(f"unknown expr tag {tag}")


def _flat_inputs(group):
    # Flatten each input once per group (ravel of a non-contiguous array would
    # otherwise copy the whole array again for every tile).
    return {t.id: np.ascontiguousarray(t._data).ravel() for t in group.leaves}


def _check_tile_size(tile_size):
    if not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError(f"tile_size must be a positive int, got {tile_size!r}")


def realize_fused_tiled(root, tile_size=4096, backend=None):
    """Interpreted tiled execution. With `backend` (e.g. a BudgetedBackend),
    every per-tile op is dispatched through it -- including its checks."""
    _check_tile_size(tile_size)
    from .backends import _execute_node_backend

    def run(g):
        flat = _flat_inputs(g)
        n = int(np.prod(g.root.shape))
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, tile_size):
            end = min(start + tile_size, n)
            out[start:end] = _eval_expr_tile(g.expr, flat, start, end, backend)
        return out.reshape(g.root.shape)

    run_other = (lambda node: _execute_node_backend(node, backend)) if backend else _execute_node
    return execute_groups(root, run, run_other)


def realize_compiled_tiled(root, tile_size=4096, use_cache=True):
    """Tiled execution through the compiled Python kernel: the same compiled
    function is called once per tile on array slices."""
    _check_tile_size(tile_size)

    def run(g):
        fn, _ = get_python_kernel(g.key, use_cache)
        flat = [np.ascontiguousarray(t._data).ravel() for t in g.leaves]
        n = int(np.prod(g.root.shape))
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, tile_size):
            end = min(start + tile_size, n)
            out[start:end] = fn(*[a[start:end] for a in flat])
        return out.reshape(g.root.shape)

    return execute_groups(root, run)
