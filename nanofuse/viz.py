"""Render the computation graph as Graphviz DOT -- before fusion (every op is
its own node) and after fusion (the fusible chain collapses into one
FUSED KERNEL node, boundaries stay separate).

Colors are dark-fill / bright-border, matching the app's dark theme (instead
of Graphviz's default white canvas + solid light node fills)."""
from .core import Op
from .core import topo_sort
from .fusion import partition

_COLORS = {
    Op.LEAF: {"fill": "#132a1c", "border": "#4ade80"},    # dark green -- input data
    Op.MATMUL: {"fill": "#2a1d0f", "border": "#fb923c"},  # dark orange -- fusion boundary op
    Op.ADD: {"fill": "#111f33", "border": "#60a5fa"},     # dark blue -- elementwise
    Op.MUL: {"fill": "#111f33", "border": "#60a5fa"},
    Op.RELU: {"fill": "#111f33", "border": "#60a5fa"},
}
_DEFAULT_COLOR = {"fill": "#1a1e26", "border": "#6b7280"}

_GRAPH_HEADER = (
    'digraph G {\n'
    'bgcolor="transparent";\n'
    'rankdir=BT;\n'
    'node [shape=box, style="filled,rounded", fontname="Helvetica", fontsize=11, '
    'fontcolor="#e5e7eb", penwidth=1.6];\n'
    'edge [color="#3b5169", arrowsize=0.7, penwidth=1.2];\n'
)


def graph_dot_before(root):
    lines = [_GRAPH_HEADER]
    for node in topo_sort(root):
        c = _COLORS.get(node.op, _DEFAULT_COLOR)
        label = f"{node.op.name}\\n{node.shape}"
        lines.append(f'  n{node.id} [label="{label}", fillcolor="{c["fill"]}", color="{c["border"]}"];')
        for inp in node.inputs:
            lines.append(f"  n{inp.id} -> n{node.id};")
    lines.append("}")
    return "\n".join(lines)


def graph_dot_after(root):
    """One node per execution group: each elementwise group is a FUSED KERNEL,
    each MATMUL stays its own node. Returns (dot_source, n_fused_kernels)."""
    groups = partition(root)
    group_ids = {g.root.id for g in groups}
    lines = [_GRAPH_HEADER]
    n_kernels = 0
    drawn_inputs = set()
    for g in groups:
        if g.expr is not None:
            n_kernels += 1
            lines.append(
                f'  n{g.root.id} [label="FUSED KERNEL {n_kernels}\\n{len(g.leaves)} inputs -> 1 pass\\n{g.root.shape}", '
                f'fillcolor="#241208", color="#fb923c", fontcolor="#fed7aa", shape=box3d, fontsize=12];'
            )
        else:
            c = _COLORS.get(g.root.op, _DEFAULT_COLOR)
            lines.append(f'  n{g.root.id} [label="{g.root.op.name}\\n{g.root.shape}", '
                         f'fillcolor="{c["fill"]}", color="{c["border"]}"];')
        for t in g.leaves:
            if t.id not in group_ids and t.id not in drawn_inputs:
                drawn_inputs.add(t.id)
                c = _COLORS.get(t.op, _DEFAULT_COLOR)
                lines.append(f'  n{t.id} [label="{t.op.name}\\n{t.shape}", '
                             f'fillcolor="{c["fill"]}", color="{c["border"]}"];')
            lines.append(f"  n{t.id} -> n{g.root.id};")
    if not groups:   # the graph is a single leaf
        lines.append(f'  n{root.id} [label="LEAF\\n{root.shape}"];')
    lines.append("}")
    return "\n".join(lines), n_kernels
