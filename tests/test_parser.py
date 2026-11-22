import numpy as np
import pytest

from nanofuse.parser import build_from_expression, ExpressionError


def test_expression_with_sub_constants_and_neg():
    root, leaves, _ = build_from_expression("(-a + 2 * b - 0.5).relu() - c", n=6)
    a, b, c = (t._data for t in leaves)
    np.testing.assert_allclose(root.realize(), np.maximum(-a + 2 * b - 0.5, 0) - c, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("src", [
    "__import__('os').system('echo hi')",
    "a.__class__",
    "a / b",
    "a ** 2",
    "a.relu(b)",
    "a.matmul()",
    "a.relu(x=1)",
    "'text' + a",
    "1 + 2",
    "(2).relu()",
    "",
])
def test_rejected_inputs(src):
    with pytest.raises(ExpressionError):
        build_from_expression(src, n=3)
