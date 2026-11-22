"""JIT behaviour (audit item A3)."""
import numpy as np
import pytest

from nanofuse import jit
from conftest import arr


def test_constants_created_inside_the_function():
    @jit.compile
    def f(x):
        return (x + np.ones((3, 3), np.float32)) * 2.0

    for seed in range(3):                                  # constants survive repeated calls
        xa = arr((3, 3), seed)
        np.testing.assert_allclose(f(xa), (xa + 1) * 2, rtol=1e-6)
    assert f.trace_count == 1


def test_one_trace_per_shape_signature():
    @jit.compile
    def g(x, y):
        return (x * y).relu()

    a, b = arr((3, 3), 0), arr((5, 5), 1)
    for x in (a, b, a, b, a):
        np.testing.assert_allclose(g(x, x), np.maximum(x * x, 0))
    assert g.trace_count == 2 and g.call_count == 5


def test_inputs_are_converted_to_float32():
    @jit.compile
    def g(x, y):
        return x + y

    out = g([[1.0, 2.0]], np.array([[3.0, 4.0]], dtype=np.float64))
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, [[4.0, 6.0]])


def test_residual_block_matches_numpy():
    @jit.compile
    def block(x, w, b):
        return (x.matmul(w) + b).relu() + x

    x, w, b = arr((4, 4), 0), arr((4, 4), 1), arr((4, 4), 2)
    for _ in range(2):
        np.testing.assert_allclose(block(x, w, b), np.maximum(x @ w + b, 0) + x, rtol=1e-5, atol=1e-5)


def test_root_is_matmul_or_an_input():
    mm = jit.compile(lambda x: x.matmul(x))
    ident = jit.compile(lambda x, y: y)
    e = np.eye(2, dtype=np.float32) * 3
    np.testing.assert_array_equal(mm(e), e @ e)
    np.testing.assert_array_equal(ident(e, e * 2), e * 2)


def test_non_tensor_return_is_rejected():
    with pytest.raises(TypeError, match="must return a LazyTensor"):
        jit.compile(lambda x: 3.0)(np.ones(2))


def test_results_are_independent_between_calls():
    f = jit.compile(lambda x: (x * 2.0).relu())
    r1 = f(np.ones(3))
    r2 = f(np.full(3, 5.0))
    np.testing.assert_array_equal(r1, 2.0)      # first result not overwritten
    np.testing.assert_array_equal(r2, 10.0)
