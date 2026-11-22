"""Timing helpers shared by the app and the benchmark scripts."""
import time
import numpy as np
from .core import LazyTensor, Op, topo_sort


def benchmark(fn, n_runs=15, warmup=2):
    """Time `fn()` n_runs times after `warmup` untimed calls.
    Reports the median (robust to outliers) as well as mean and std, in ms."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000
    return {"median_ms": float(np.median(times)), "mean_ms": float(times.mean()),
            "std_ms": float(times.std())}


def rebuild_graph(root):
    """Return a fresh, unrealized copy of the graph under `root` whose leaves
    share the original input arrays. Used so benchmarks time graph
    construction + execution on fixed inputs, without generating new random
    data inside the timed region."""
    new = {}
    for node in topo_sort(root):
        if node.op == Op.LEAF:
            if node._data is None:
                raise ValueError("cannot rebuild a graph whose leaf has no data")
            new[node.id] = LazyTensor(Op.LEAF, data=node._data, shape=node.shape)
        else:
            new[node.id] = LazyTensor(node.op, inputs=[new[i.id] for i in node.inputs], shape=node.shape)
    return new[root.id]


def make_leaves(n, seed=None):
    rng = np.random.default_rng(seed)
    shape = (n, n)
    return tuple(LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32)) for _ in range(3))
