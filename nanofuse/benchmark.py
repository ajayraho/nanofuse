"""Timing harness used across the notebook and the app."""
import time
import numpy as np
from .core import LazyTensor


def benchmark(build_and_run, n_runs=15):
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        build_and_run()
        times.append(time.perf_counter() - t0)
    return {"mean_ms": float(np.mean(times) * 1000), "std_ms": float(np.std(times) * 1000)}


def make_leaves(n, seed=None):
    rng = np.random.default_rng(seed)
    shape = (n, n)
    return (LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32)),
            LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32)),
            LazyTensor.from_numpy(rng.standard_normal(shape).astype(np.float32)))
