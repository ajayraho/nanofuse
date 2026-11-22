"""Operator fusion pass.

1. `partition(root)` splits the whole graph into *groups*, in execution order.
   An elementwise group is a maximal tree of ADD/MUL/RELU nodes that becomes a
   single fused kernel; every other node (MATMUL) is a group of its own.
   Every group is fused -- not just the one at the root.

2. A node is a group boundary (computed once, then read by the kernels that
   use it) when it is:
     - a leaf, or already realized,
     - not elementwise (MATMUL),
     - consumed by more than one node, so it is never recomputed, or
     - more than MAX_FUSED_DEPTH levels below its group root. This bounds the
       size of each generated kernel and keeps every recursive walk over a
       fused expression shallow, so arbitrarily deep graphs work.

3. `canonicalize(expr)` numbers a group's distinct inputs in the order a fixed
   left-to-right walk first meets them, and returns a structural key such as
   ('mul', ('add', ('leaf', 0), ('leaf', 1)), ('leaf', 2)). The key says both
   what the kernel computes and which argument goes where, and the code
   generators produce source from the key alone -- so two groups with the same
   key can always safely share one compiled kernel.
"""
from collections import namedtuple

import numpy as np
from .core import Op, topo_sort, _execute_node

MAX_FUSED_DEPTH = 64

FusedGroup = namedtuple("FusedGroup", ["root", "expr", "leaves", "key"])
FusedGroup.__doc__ = """One unit of execution.

root   -- the LazyTensor this group produces
expr   -- fused expression tree, or None for a non-fusible op (MATMUL)
leaves -- input tensors in canonical argument order (for MATMUL: its inputs)
key    -- canonical structural key (None for non-fusible ops)"""


def is_elementwise(op):
    return op in (Op.ADD, Op.MUL, Op.RELU)


def count_consumers(root):
    counts = {}
    for node in topo_sort(root):
        for inp in node.inputs:
            counts[inp.id] = counts.get(inp.id, 0) + 1
    return counts


def build_fused_expr(node, consumer_counts, root_id, depth=0):
    """Return (expr, boundary_tensor_set) for the fused tree rooted at `node`."""
    is_root = node.id == root_id
    is_boundary = (
        node.op == Op.LEAF
        or not is_elementwise(node.op)
        or (not is_root and node._data is not None)
        or (not is_root and consumer_counts.get(node.id, 0) > 1)
        or (not is_root and depth >= MAX_FUSED_DEPTH)
    )
    if is_boundary:
        return ('leaf', node), {node}

    if node.op in (Op.ADD, Op.MUL):
        tag = 'add' if node.op == Op.ADD else 'mul'
        l_expr, l_b = build_fused_expr(node.inputs[0], consumer_counts, root_id, depth + 1)
        r_expr, r_b = build_fused_expr(node.inputs[1], consumer_counts, root_id, depth + 1)
        return (tag, l_expr, r_expr), l_b | r_b
    if node.op == Op.RELU:
        e, b = build_fused_expr(node.inputs[0], consumer_counts, root_id, depth + 1)
        return ('relu', e), b
    raise ValueError(f"unreachable: {node.op}")


def canonicalize(expr):
    """Return (key, leaves) -- see the module docstring."""
    index, leaves = {}, []

    def walk(e):
        tag = e[0]
        if tag == 'leaf':
            t = e[1]
            if t.id not in index:
                index[t.id] = len(leaves)
                leaves.append(t)
            return ('leaf', index[t.id])
        if tag in ('add', 'mul'):
            return (tag, walk(e[1]), walk(e[2]))
        if tag == 'relu':
            return (tag, walk(e[1]))
        raise ValueError(f"unknown expr tag {tag}")

    return walk(expr), leaves


def partition(root):
    """Split the graph under `root` into groups, returned in execution order."""
    counts = count_consumers(root)
    groups = {}
    stack = [root]
    while stack:
        n = stack.pop()
        if n.id in groups or n.op == Op.LEAF or n._data is not None:
            continue
        if is_elementwise(n.op):
            expr, _ = build_fused_expr(n, counts, n.id)
            key, leaves = canonicalize(expr)
            groups[n.id] = FusedGroup(n, expr, leaves, key)
        else:
            groups[n.id] = FusedGroup(n, None, list(n.inputs), None)
        stack.extend(groups[n.id].leaves)
    return [groups[n.id] for n in topo_sort(root) if n.id in groups]


def execute_groups(root, run_fused, run_other=_execute_node):
    """Generic driver shared by every fused executor (interpreted, compiled,
    tiled, C++, budgeted). `run_fused(group)` computes an elementwise group from
    its leaves' data; `run_other(node)` computes a non-fusible node.

    Group results are freed once their last consuming group has run."""
    if root._data is not None:
        return root._data
    groups = partition(root)
    remaining = {}
    for g in groups:
        for t in g.leaves:
            remaining[t.id] = remaining.get(t.id, 0) + 1
    produced = set()
    for g in groups:
        g.root._data = run_fused(g) if g.expr is not None else run_other(g.root)
        produced.add(g.root.id)
        for t in g.leaves:
            remaining[t.id] -= 1
            if remaining[t.id] == 0 and t.id in produced and t is not root:
                t._data = None
    return root._data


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
    """Interpreted fused execution: each group's expression tree is walked
    directly. NOTE: this still makes one NumPy call (and one temporary array)
    per op inside a group -- it removes graph-level overhead, not memory
    traffic. Only the C++ backend fuses at the memory level."""
    return execute_groups(root, lambda g: eval_expr(g.expr))
