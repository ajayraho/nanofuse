"""Build a LazyTensor graph on the fly from a user-typed expression string,
e.g. "((a + b) * c).relu()" or "(x.matmul(w) + b).relu() + x".

Deliberately small: it reuses LazyTensor's existing operator overloads
(__add__, __mul__, .relu(), .matmul()) instead of reimplementing evaluation.
A restricted AST walker (no eval()) only allows the exact grammar those
overloads support -- names, numeric constants, +, -, *, unary minus, and
calls to .relu()/.matmul(other) -- so arbitrary code execution isn't
reachable even though this takes free-text input.
"""
import ast
import numbers
import numpy as np
from .core import LazyTensor

_METHOD_ARITY = {"relu": 0, "matmul": 1}


class ExpressionError(ValueError):
    """Raised for anything the parser won't accept -- always safe to show
    the message directly to a user in the UI."""


def _build(node, env):
    if isinstance(node, ast.Expression):
        return _build(node.body, env)

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ExpressionError(f"unknown variable '{node.id}'")
        return env[node.id]

    if isinstance(node, ast.BinOp):
        left = _build(node.left, env)
        right = _build(node.right, env)
        if isinstance(left, numbers.Number) and isinstance(right, numbers.Number):
            raise ExpressionError("an operation between two constants doesn't involve any tensor")
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
        except ValueError as e:      # shape mismatch from LazyTensor
            raise ExpressionError(str(e))
        raise ExpressionError(f"only +, - and * are supported (got '{type(node.op).__name__}')")

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = _build(node.operand, env)
        return -operand

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(f"only numeric constants are supported (got {node.value!r})")
        return float(node.value)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Attribute):
            raise ExpressionError("only method calls like .relu() or .matmul(other) are supported")
        method = node.func.attr
        if method not in _METHOD_ARITY:
            raise ExpressionError(f"unsupported method '.{method}()' -- only .relu() and .matmul(other) are allowed")
        if node.keywords:
            raise ExpressionError(f".{method}() doesn't take keyword arguments")
        base = _build(node.func.value, env)
        args = [_build(a, env) for a in node.args]
        if len(args) != _METHOD_ARITY[method]:
            raise ExpressionError(f".{method}() expects {_METHOD_ARITY[method]} argument(s), got {len(args)}")
        if not isinstance(base, LazyTensor) or not all(isinstance(a, LazyTensor) for a in args):
            raise ExpressionError(f".{method}() must be called on and with tensors, not constants")
        try:
            return getattr(base, method)(*args)
        except ValueError as e:      # shape mismatch from LazyTensor
            raise ExpressionError(str(e))

    if isinstance(node, ast.Attribute):
        raise ExpressionError(f"'.{node.attr}' must be called, e.g. '.{node.attr}()'")

    raise ExpressionError(f"unsupported syntax: {type(node).__name__}")


def parse_variables(expr_str):
    """Return the sorted list of variable names referenced in expr_str."""
    tree = ast.parse(expr_str, mode="eval")
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})


def build_from_expression(expr_str, n=50, seed=0):
    """Parse expr_str and build a fresh LazyTensor graph, generating an
    n x n random leaf for every variable name found. Returns
    (root, leaves, expr_str) -- the same 3-tuple shape as nanofuse.presets
    builders, so it can be used as a drop-in replacement in the app."""
    expr_str = expr_str.strip()
    if not expr_str:
        raise ExpressionError("expression is empty")
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"couldn't parse expression: {e}")

    var_names = parse_variables(expr_str)
    if not var_names:
        raise ExpressionError("expression doesn't reference any variables")

    rng = np.random.default_rng(seed)
    env = {name: LazyTensor.from_numpy(rng.standard_normal((n, n)).astype(np.float32)) for name in var_names}

    try:
        root = _build(tree, env)
    except RecursionError:
        raise ExpressionError("expression is too deeply nested")

    if not isinstance(root, LazyTensor):
        raise ExpressionError("expression must produce a tensor (check operator precedence / parentheses)")
    return root, list(env.values()), expr_str
