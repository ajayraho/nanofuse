"""Every executor must agree with a plain-NumPy reference on every preset."""
import numpy as np
import pytest

from nanofuse.fusion import realize_fused
from nanofuse.codegen import realize_compiled
from nanofuse.tiling import realize_fused_tiled, realize_compiled_tiled
from nanofuse.backends import (NumpyBackend, LoopBackend, BudgetedBackend,
                               realize_backend, realize_fused_backend)
from nanofuse.presets import elementwise_chain, residual_block, diamond
from conftest import requires_gxx

relu = lambda v: np.maximum(v, 0)

PRESETS = {
    "chain": (lambda: elementwise_chain(n=37),
              lambda a, b, c: relu((a + b) * c)),
    "residual": (lambda: residual_block(batch=9, d=13),
                 lambda x, w, b: relu(x @ w + b) + x),
    "diamond": (lambda: diamond(n=21),
                lambda x, y: relu((x + y) * x) + relu((x + y) * y)),
}


def _cpp(root):
    from nanofuse.cpp_codegen import realize_cpp
    return realize_cpp(root)


EXECUTORS = {
    "naive": lambda r: r.realize(),
    "fused": realize_fused,
    "compiled": realize_compiled,
    "tiled": lambda r: realize_fused_tiled(r, tile_size=50),
    "tiled_budgeted": lambda r: realize_fused_tiled(
        r, tile_size=50, backend=BudgetedBackend(NumpyBackend(), 10**6)),
    "compiled_tiled": lambda r: realize_compiled_tiled(r, tile_size=50),
    "backend_naive": lambda r: realize_backend(r, NumpyBackend()),
    "backend_loop": lambda r: realize_backend(r, LoopBackend()),
    "backend_fused": lambda r: realize_fused_backend(r, NumpyBackend()),
    "cpp": pytest.param(_cpp, marks=requires_gxx),
}


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("executor", EXECUTORS.values(), ids=EXECUTORS.keys())
def test_matches_numpy_reference(preset, executor):
    build, reference = PRESETS[preset]
    root, leaves, _ = build()
    expected = reference(*[t._data for t in leaves])
    result = executor(root)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_executors_do_not_modify_inputs():
    root, leaves, _ = diamond(n=8)
    before = [t._data.copy() for t in leaves]
    realize_compiled(root)
    for t, b in zip(leaves, before):
        np.testing.assert_array_equal(t._data, b)
