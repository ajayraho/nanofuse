"""The memory-budget demonstration is enforced by the code, not just asserted (B3)."""
import numpy as np
import pytest

from nanofuse.backends import NumpyBackend, BudgetedBackend, realize_backend, realize_fused_backend
from nanofuse.tiling import realize_fused_tiled
from conftest import arr, leaf

N, BUDGET = 64, 1000          # 4096-element tensors, 1000-element budget


def _graph():
    a, b, c = (leaf(arr((N, N), s)) for s in range(3))
    ref = np.maximum((a._data + b._data) * c._data, 0)
    return ((a + b) * c).relu(), ref


def test_untiled_paths_exceed_the_budget():
    bb = BudgetedBackend(NumpyBackend(), BUDGET)
    with pytest.raises(MemoryError):
        realize_backend(_graph()[0], bb)
    with pytest.raises(MemoryError):
        realize_fused_backend(_graph()[0], bb)


def test_tiled_path_runs_every_op_through_the_budget_check():
    calls = []

    class Spy(BudgetedBackend):
        def _check(self, *arrays):
            calls.extend(a.size for a in arrays)
            super()._check(*arrays)

    root, ref = _graph()
    np.testing.assert_allclose(realize_fused_tiled(root, tile_size=BUDGET, backend=Spy(NumpyBackend(), BUDGET)), ref)
    assert calls and max(calls) <= BUDGET


def test_tile_larger_than_budget_is_rejected():
    with pytest.raises(MemoryError):
        realize_fused_tiled(_graph()[0], tile_size=BUDGET + 1, backend=BudgetedBackend(NumpyBackend(), BUDGET))


@pytest.mark.parametrize("bad", [0, -5, 2.5])
def test_invalid_tile_size(bad):
    with pytest.raises(ValueError):
        realize_fused_tiled(_graph()[0], tile_size=bad)
