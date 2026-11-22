"""Regression tests for the kernel cache (audit item A1).

The old cache key ignored which input feeds which leaf, so a kernel compiled
for one expression was silently reused for a different one."""
import numpy as np
import pytest

from nanofuse.codegen import realize_compiled, cache_size
from nanofuse.fusion import canonicalize, build_fused_expr, count_consumers
from conftest import arr, leaf, requires_gxx


def _cpp(root):
    from nanofuse.cpp_codegen import realize_cpp
    return realize_cpp(root)


BACKENDS = [pytest.param(realize_compiled, id="python"),
            pytest.param(_cpp, id="cpp", marks=requires_gxx)]

A = np.full((3, 3), 1.0, np.float32)
B = np.full((3, 3), 2.0, np.float32)
C = np.full((3, 3), 10.0, np.float32)


@pytest.mark.parametrize("run", BACKENDS)
def test_same_structure_different_leaf_order(run):
    a, b, c = leaf(A), leaf(B), leaf(C)
    np.testing.assert_array_equal(run((a + b) * c), 30.0)
    a, b, c = leaf(A), leaf(B), leaf(C)
    np.testing.assert_array_equal(run((c + b) * a), 12.0)


@pytest.mark.parametrize("run", BACKENDS)
def test_same_expression_leaves_created_in_reverse_order(run):
    a, b, c = leaf(A), leaf(B), leaf(C)
    run((a + b) * c)
    c2, b2, a2 = leaf(C), leaf(B), leaf(A)      # ids now in the opposite order
    np.testing.assert_array_equal(run((a2 + b2) * c2), 30.0)


@pytest.mark.parametrize("run", BACKENDS)
@pytest.mark.parametrize("first_repeated", [True, False])
def test_repeated_leaf_vs_distinct_leaves(run, first_repeated):
    # Previously: TypeError in Python; undefined behaviour (garbage output) in C++.
    def repeated():
        a = leaf(A)
        np.testing.assert_array_equal(run(a + a), 2.0)

    def distinct():
        np.testing.assert_array_equal(run(leaf(A) + leaf(B)), 3.0)

    for f in ((repeated, distinct) if first_repeated else (distinct, repeated)):
        f()


def test_equivalent_graphs_share_one_kernel():
    for _ in range(3):
        x, y = leaf(arr((4, 4), 0)), leaf(arr((4, 4), 1))
        realize_compiled((x * y).relu())
    assert cache_size() == 1


def _key(root):
    expr, _ = build_fused_expr(root, count_consumers(root), root.id)
    return canonicalize(expr)


def test_canonical_key_distinguishes_leaf_identity():
    a, b = leaf(A), leaf(B)
    key_aa, leaves_aa = _key(a + a)
    key_ab, leaves_ab = _key(a + b)
    assert key_aa == ('add', ('leaf', 0), ('leaf', 0)) and leaves_aa == [a]
    assert key_ab == ('add', ('leaf', 0), ('leaf', 1)) and leaves_ab == [a, b]
