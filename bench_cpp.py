"""Benchmark the C++/OpenMP backend against NumPy on the same fused chain.

    python bench_cpp.py

Requires g++ with OpenMP on PATH. The first run compiles the kernels (a few
seconds); they are cached on disk for later runs. Inputs are generated once,
outside the timed region; every path gets warm-up calls and the median of
several runs is reported.

The cleanest evidence of memory-level fusion is the 1-thread C++ vs NumPy
line: same core count, but NumPy materializes a temporary array per op and
C++ makes one pass over memory.
"""
import numpy as np

from nanofuse.core import LazyTensor
from nanofuse.benchmark import benchmark, rebuild_graph
from nanofuse.cpp_codegen import realize_cpp, max_threads
from nanofuse.presets import PRESETS
from bench_common import describe_machine


def main():
    print(describe_machine())
    print("\n=== correctness check (C++ vs naive NumPy executor) ===")
    for name, builder in PRESETS.items():
        root, _, _ = builder()
        expected = rebuild_graph(root).realize()
        ok = np.allclose(expected, realize_cpp(rebuild_graph(root)), atol=1e-4)
        print(f"{name:35s} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(1)

    n_cores = max_threads()
    n = 4000
    rng = np.random.default_rng(0)
    a_np, b_np, c_np = (rng.standard_normal((n, n)).astype(np.float32) for _ in range(3))
    template = ((LazyTensor.from_numpy(a_np) + LazyTensor.from_numpy(b_np)) * LazyTensor.from_numpy(c_np)).relu()
    print(f"\nOpenMP processors: {n_cores} | array: {n}x{n} = {n * n:,} float32 elements\n")

    r_numpy = benchmark(lambda: np.maximum((a_np + b_np) * c_np, 0), n_runs=10)["median_ms"]
    r_cpp_1 = benchmark(lambda: realize_cpp(rebuild_graph(template), num_threads=1), n_runs=10)["median_ms"]
    r_cpp_all = benchmark(lambda: realize_cpp(rebuild_graph(template), num_threads=n_cores), n_runs=10)["median_ms"]

    print(f"NumPy (one temporary per op, 1 core):  {r_numpy:8.2f} ms")
    print(f"C++ fused, 1 OpenMP thread:            {r_cpp_1:8.2f} ms   ({r_numpy / r_cpp_1:.2f}x vs NumPy)")
    print(f"C++ fused, {n_cores:>2} OpenMP threads:          {r_cpp_all:8.2f} ms   ({r_numpy / r_cpp_all:.2f}x vs NumPy)")
    print(f"OpenMP scaling 1 -> {n_cores} threads:         {r_cpp_1 / r_cpp_all:.2f}x")


if __name__ == "__main__":
    main()
