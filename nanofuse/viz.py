"""Render the computation graph as Graphviz DOT -- before fusion (every op is
its own node) and after fusion (the fusible chain collapses into one
FUSED KERNEL node, boundaries stay separate).

Colors are dark-fill / bright-border, matching the app's dark theme (instead
of Graphviz's default white canvas + solid light node fills)."""
from .core import Op
from .core import topo_sort
from .fusion import count_consumers, build_fused_expr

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
    counts = count_consumers(root)
    expr, boundaries = build_fused_expr(root, counts, root.id)
    ordered = sorted(boundaries, key=lambda t: t.id)

    lines = [_GRAPH_HEADER]
    lines.append(
        f'  fused [label="FUSED KERNEL\\n({len(ordered)} inputs -> 1 pass)", '
        f'fillcolor="#241208", color="#fb923c", fontcolor="#fed7aa", shape=box3d, fontsize=12];'
    )
    for t in ordered:
        c = _COLORS.get(t.op, _DEFAULT_COLOR)
        label = f"{t.op.name}\\n{t.shape}"
        lines.append(f'  n{t.id} [label="{label}", fillcolor="{c["fill"]}", color="{c["border"]}"];')
        lines.append(f"  n{t.id} -> fused;")
    lines.append("}")
    return "\n".join(lines), len(ordered)
