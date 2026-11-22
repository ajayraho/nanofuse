"""Graph partitioning, fan-out, depth limits and memory release (A4, A5, A6)."""
import numpy as np
import pytest

from nanofuse.core import LazyTensor
from nanofuse.fusion import partition, realize_fused, MAX_FUSED_DEPTH
from nanofuse.codegen import realize_compiled, kernel_sources
from nanofuse.tiling import realize_fused_tiled, realize_compiled_tiled
from nanofuse.backends import NumpyBackend, realize_fused_backend
from nanofuse.presets import diamond
from conftest import arr, leaf, requires_gxx


class CountingBackend(NumpyBackend):
    def __init__(self):
        self.calls = {"add": 0, "mul": 0, "relu": 0, "matmul": 0}

    def add(self, a, b): self.calls["add"] += 1; return super().add(a, b)
    def mul(self, a, b): self.calls["mul"] += 1; return super().mul(a, b)
    def relu(self, a): self.calls["relu"] += 1; return super().relu(a)
    def matmul(self, a, b): self.calls["matmul"] += 1; return super().matmul(a, b)


def test_shared_subgraph_is_computed_once():
    root, _, _ = diamond(n=6)
    be = CountingBackend()
    realize_fused_backend(root, be)
    # shared = x + y is consumed twice but must be computed once: 2 adds total.
    assert be.calls == {"add": 2, "mul": 2, "relu": 2, "matmul": 0}


def test_fusion_happens_below_a_matmul_boundary():
    x, w, b, c = (leaf(arr(s, i)) for i, s in enumerate([(4, 5), (5, 3), (4, 5), (4, 3)]))
    root = ((x + b).relu().matmul(w) + c).relu()
    groups = partition(root)
    kinds = ["fused" if g.expr is not None else g.root.op.name for g in groups]
    assert kinds == ["fused", "MATMUL", "fused"]
    assert len(kernel_sources(root)) == 2
    xa, wa, ba, ca = (t._data for t in (x, w, b, c))
    np.testing.assert_allclose(realize_compiled(root),
                               np.maximum(np.maximum(xa + ba, 0) @ wa + ca, 0), rtol=1e-5)


def _deep_chain(depth):
    xa = arr((3, 3), 0)
    x = leaf(xa)
    y = x
    for i in range(depth):
        y = (y + x).relu() if i % 2 else y * 0.5 + x
    ref = xa.copy()
    for i in range(depth):
        ref = np.maximum(ref + xa, 0) if i % 2 else ref * 0.5 + xa
    return y, ref


def _cpp(root):
    from nanofuse.cpp_codegen import realize_cpp
    return realize_cpp(root)


@pytest.mark.parametrize("depth", [MAX_FUSED_DEPTH + 1, 300, 3000])
@pytest.mark.parametrize("run", [
    lambda r: r.realize(), realize_fused, realize_compiled,
    lambda r: realize_fused_tiled(r, tile_size=4), lambda r: realize_compiled_tiled(r, tile_size=4),
    pytest.param(_cpp, marks=requires_gxx),
], ids=["naive", "fused", "compiled", "tiled", "compiled_tiled", "cpp"])
def test_deep_graphs(depth, run):
    # Previously: SyntaxError (too many nested parentheses) at ~300 ops and
    # RecursionError at ~1000 ops.
    if depth == 3000 and run is _cpp:
        depth = 400          # keep the number of g++ invocations small
    root, ref = _deep_chain(depth)
    np.testing.assert_allclose(run(root), ref, rtol=1e-4, atol=1e-4)


def test_fused_groups_are_depth_bounded():
    root, _ = _deep_chain(1000)
    for g in partition(root):
        if g.expr is not None:
            def depth(e):
                return 0 if e[0] == 'leaf' else 1 + max(depth(c) for c in e[1:])
            assert depth(g.expr) <= MAX_FUSED_DEPTH + 1


@pytest.mark.parametrize("run", [lambda r: r.realize(), realize_compiled], ids=["naive", "compiled"])
def test_intermediates_are_released(run):
    x, y = leaf(arr((4, 4), 0)), leaf(arr((4, 4), 1))
    shared = x * y
    a = shared.matmul(y)              # MATMUL group boundary
    root = (a + shared).relu()
    run(root)
    assert root.is_realized()
    assert x.is_realized() and y.is_realized()       # inputs are never freed
    assert not shared.is_realized() and not a.is_realized()


def test_previously_realized_nodes_are_kept_and_reused():
    x, y = leaf(arr((4, 4), 0)), leaf(arr((4, 4), 1))
    s = x + y
    s.realize()
    kept = s._data
    realize_compiled((s * x).relu())
    assert s._data is kept
