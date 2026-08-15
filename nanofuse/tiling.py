"""Tiled execution: evaluate the fused expression/kernel on tile_size-sized
slices of the output instead of the whole array at once -- bounds the working
set to O(tile_size) regardless of total tensor size, mimicking streaming a
computation through a memory tier too small to hold the full tensor."""
import numpy as np
from .fusion import count_consumers, build_fused_expr, eval_expr
from .codegen import compile_fused


def _eval_expr_tile(expr, start, end):
    tag = expr[0]
    if tag == 'leaf':
        return expr[1]._data.ravel()[start:end]
    if tag == 'add':
        return _eval_expr_tile(expr[1], start, end) + _eval_expr_tile(expr[2], start, end)
    if tag == 'mul':
        return _eval_expr_tile(expr[1], start, end) * _eval_expr_tile(expr[2], start, end)
    if tag == 'relu':
        return np.maximum(_eval_expr_tile(expr[1], start, end), 0)
    raise ValueError(f"unknown expr tag {tag}")


def realize_fused_tiled(root, tile_size=4096):
    """Interpreted tiled execution (no codegen) -- kept for comparison."""
    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    for t in boundary_tensors:
        t.realize()

    n = int(np.prod(root.shape))
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, tile_size):
        end = min(start + tile_size, n)
        out[start:end] = _eval_expr_tile(expr, start, end)
    result = out.reshape(root.shape)
    root._data = result
    return result


def realize_compiled_tiled(root, tile_size=4096, use_cache=True):
    """Tiled execution using the real compiled kernel from codegen.py --
    the same compiled function is called once per tile on array slices,
    so it never touches more than `tile_size` elements per call."""
    fn, ordered, src = compile_fused(root, use_cache=use_cache)
    for t in ordered:
        t.realize()

    flat_args = [t._data.ravel() for t in ordered]
    n = int(np.prod(root.shape))
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, tile_size):
        end = min(start + tile_size, n)
        tile_args = [a[start:end] for a in flat_args]
        out[start:end] = fn(*tile_args)
    result = out.reshape(root.shape)
    root._data = result
    return result, src
