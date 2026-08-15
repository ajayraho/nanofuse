"""Example graphs the app lets you pick from."""
import numpy as np
from .core import LazyTensor


def elementwise_chain(n=200, seed=0):
    """((a + b) * c).relu() -- a plain elementwise chain, everything fuses."""
    rng = np.random.default_rng(seed)
    shape = (n, n)
    a = LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32))
    b = LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32))
    c = LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32))
    return ((a + b) * c).relu(), [a, b, c], "((a + b) * c).relu()"


def residual_block(batch=64, d=128, seed=0):
    """relu(matmul(x, w) + b) + x -- a transformer/CNN-style residual block.
    matmul is a fusion boundary; bias-add + relu + residual-add fuse around it."""
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((batch, d)).astype(np.float32)
    w_np = (rng.standard_normal((d, d)) * 0.1).astype(np.float32)
    b_np = np.broadcast_to((rng.standard_normal((1, d)) * 0.1).astype(np.float32), (batch, d)).copy()

    x = LazyTensor.from_numpy(x_np)
    w = LazyTensor.from_numpy(w_np)
    b = LazyTensor.from_numpy(b_np)
    block = (x.matmul(w) + b).relu() + x
    return block, [x, w, b], "relu(matmul(x, w) + b) + x"


def diamond(n=100, seed=0):
    """A shared subgraph consumed twice -- proves fusion doesn't duplicate work.
    shared = x + y; left = relu(shared * x); right = relu(shared * y); left + right"""
    rng = np.random.default_rng(seed)
    shape = (n, n)
    x = LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32))
    y = LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32))
    shared = x + y
    left = (shared * x).relu()
    right = (shared * y).relu()
    combined = left + right
    return combined, [x, y], "shared=x+y; relu(shared*x) + relu(shared*y)"


PRESETS = {
    "Elementwise chain": elementwise_chain,
    "Residual block (matmul boundary)": residual_block,
    "Diamond (shared subgraph)": diamond,
}
