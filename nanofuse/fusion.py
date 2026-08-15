"""Operator fusion pass: rewrite elementwise chains into a single expression tree.

Rules: only ADD/MUL/RELU fuse (MATMUL is a boundary), and a node with more than
one consumer is never inlined -- it's computed once and treated as a boundary,
so shared subgraphs are never recomputed.
"""
import numpy as np
from .core import Op, topo_sort


def is_elementwise(op):
    return op in (Op.ADD, Op.MUL, Op.RELU)


def count_consumers(root):
    counts = {}
    for node in topo_sort(root):
        for inp in node.inputs:
            counts[inp.id] = counts.get(inp.id, 0) + 1
    return counts


def build_fused_expr(node, consumer_counts, root_id):
    is_boundary = (
        node.op == Op.LEAF
        or not is_elementwise(node.op)
        or (node.id != root_id and consumer_counts.get(node.id, 0) > 1)
    )
    if is_boundary:
        return ('leaf', node), {node}

    if node.op == Op.ADD:
        l_expr, l_b = build_fused_expr(node.inputs[0], consumer_counts, root_id)
        r_expr, r_b = build_fused_expr(node.inputs[1], consumer_counts, root_id)
        return ('add', l_expr, r_expr), l_b | r_b
    if node.op == Op.MUL:
        l_expr, l_b = build_fused_expr(node.inputs[0], consumer_counts, root_id)
        r_expr, r_b = build_fused_expr(node.inputs[1], consumer_counts, root_id)
        return ('mul', l_expr, r_expr), l_b | r_b
    if node.op == Op.RELU:
        e, b = build_fused_expr(node.inputs[0], consumer_counts, root_id)
        return ('relu', e), b
    raise ValueError(f"unreachable: {node.op}")


def eval_expr(expr):
    tag = expr[0]
    if tag == 'leaf':
        return expr[1]._data
    if tag == 'add':
        return eval_expr(expr[1]) + eval_expr(expr[2])
    if tag == 'mul':
        return eval_expr(expr[1]) * eval_expr(expr[2])
    if tag == 'relu':
        return np.maximum(eval_expr(expr[1]), 0)
    raise ValueError(f"unknown expr tag {tag}")


def realize_fused(root):
    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    for t in boundary_tensors:
        t.realize()
    result = eval_expr(expr)
    root._data = result
    return result
