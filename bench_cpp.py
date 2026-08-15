"""Run this locally to benchmark the C++/OpenMP backend on your own machine:

    python bench_cpp.py

Requires g++ with OpenMP on PATH (confirmed working if you can already compile
and run the omp test program). Compiles a small shared library on first run
(a few seconds), then times NumPy vs single-threaded C++ vs all-core C++ on
the same fused elementwise chain.
"""
import time
import numpy as np

from nanofuse.core import LazyTensor
from nanofuse.cpp_codegen import realize_cpp, max_threads, clear_cache
from nanofuse.presets import PRESETS


def bench(fn, n_runs=8):
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000)


def main():
    clear_cache()

    print("=== correctness check ===")
    for name, builder in PRESETS.items():
        expected = builder()[0].realize()
        cpp_result = realize_cpp(builder()[0])
        ok = np.allclose(expected, cpp_result, atol=1e-3)
        print(f"{name:35s} {'OK' if ok else 'MISMATCH -- something is wrong'}")

    n_cores = max_threads()
    print()
    print(f"hardware cores detected: {n_cores}")

    n = 4000  # 16M elements, ~64MB per array -- plenty of parallel work, lighter on memory
    a_np, b_np, c_np = [np.random.randn(n, n).astype(np.float32) for _ in range(3)]

    def make_graph():
        a = LazyTensor.from_numpy(a_np)
        b = LazyTensor.from_numpy(b_np)
        c = LazyTensor.from_numpy(c_np)
        return ((a + b) * c).relu()

    print(f"array: {n}x{n} = {n * n:,} elements")
    print()

    r_numpy = bench(lambda: np.maximum((a_np + b_np) * c_np, 0))
    r_cpp_1 = bench(lambda: realize_cpp(make_graph(), num_threads=1))
    r_cpp_all = bench(lambda: realize_cpp(make_graph(), num_threads=n_cores))

    print(f"NumPy (single-threaded, vectorized C):      {r_numpy:.2f}ms")
    print(f"C++ codegen, 1 OpenMP thread:                {r_cpp_1:.2f}ms")
    print(f"C++ codegen, {n_cores} OpenMP threads:                 {r_cpp_all:.2f}ms")
    print(f"OpenMP scaling (1 -> {n_cores} threads):     {r_cpp_1 / r_cpp_all:.2f}x")
    print(f"C++ ({n_cores} threads) vs NumPy:            {r_numpy / r_cpp_all:.2f}x")


if __name__ == "__main__":
    main()
