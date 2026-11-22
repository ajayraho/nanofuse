"""Shape validation and operator coverage (audit items A2, B8)."""
import numpy as np
import pytest

from nanofuse.core import LazyTensor
from nanofuse.codegen import realize_compiled
from conftest import arr, leaf, requires_gxx


@pytest.mark.parametrize("lhs,rhs", [((4, 4), (4,)), ((4,), (4, 4)), ((4, 4), (1, 4)), ((2, 3), (3, 2))])
@pytest.mark.parametrize("op", ["add", "mul", "sub"])
def test_elementwise_shape_mismatch_raises(lhs, rhs, op):
    x, y = leaf(np.ones(lhs)), leaf(np.ones(rhs))
    with pytest.raises(ValueError, match="shape mismatch"):
        {"add": lambda: x + y, "mul": lambda: x * y, "sub": lambda: x - y}[op]()


def test_numpy_operand_with_wrong_shape_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        leaf(np.ones((4, 4))) + np.ones(4)


@pytest.mark.parametrize("lhs,rhs", [((2, 3), (5, 7)), ((3,), (3, 3)), ((2, 2, 2), (2, 2))])
def test_matmul_shape_checks(lhs, rhs):
    with pytest.raises(ValueError, match="matmul"):
        leaf(np.ones(lhs)).matmul(leaf(np.ones(rhs)))


def test_matmul_shape_metadata():
    assert leaf(np.ones((2, 3))).matmul(leaf(np.ones((3, 5)))).shape == (2, 5)


def test_scalars_sub_and_neg():
    xa, ya = arr((5, 5), 0), arr((5, 5), 1)
    x, y = leaf(xa), leaf(ya)
    graph = (2 * x - y + 1.5).relu() + (-x) * 0.5 - (3 - y)
    expected = np.maximum(2 * xa - ya + 1.5, 0) + (-xa) * 0.5 - (3 - ya)
    np.testing.assert_allclose(realize_compiled(graph), expected, rtol=1e-5, atol=1e-5)


@requires_gxx
def test_cpp_rejects_mismatched_input_at_ffi_boundary():
    # Bypass the graph-construction check by corrupting a leaf afterwards:
    # the C++ runner must still refuse, rather than read out of bounds.
    from nanofuse.cpp_codegen import realize_cpp
    x, y = leaf(np.ones((4, 4))), leaf(np.ones((4, 4)))
    root = x + y
    y._data = np.ones(4, np.float32)
    with pytest.raises(ValueError, match="kernel needs 16"):
        realize_cpp(root)
