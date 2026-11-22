"""Reproducible JIT benchmark: trace-once (`@jit.compile`) vs rebuilding and
re-analysing the graph on every call, across array sizes.

    python bench_jit.py

Both paths run the same compiled Python kernel on the same pre-generated
inputs; the only difference is per-call graph construction + partitioning,
a roughly fixed Python cost. Expect a large relative speedup at small sizes
that shrinks toward 1.0x as the arrays (and so the kernel's own work) grow.
Trials of the two paths are interleaved and the median is reported.
"""
import time

import numpy as np

from nanofuse import jit
from nanofuse.core import LazyTensor
from nanofuse.codegen import realize_compiled
from bench_common import describe_machine

SIZES = (32, 100, 300, 1000, 3000)
TRIALS = 7


def per_call_ms(fn, calls):
    t0 = time.perf_counter()
    for _ in range(calls):
        fn()
    return (time.perf_counter() - t0) / calls * 1000


def main():
    print(describe_machine())
    print(f"{'n':>6} {'elements':>11} {'rebuild ms':>11} {'jit ms':>9} {'saved ms':>9} {'speedup':>8}")
    rng = np.random.default_rng(0)
    for n in SIZES:
        a, b, c = (rng.standard_normal((n, n)).astype(np.float32) for _ in range(3))

        @jit.compile
        def chain(x, y, z):
            return ((x + y) * z).relu()

        def rebuild():
            return realize_compiled(((LazyTensor.from_numpy(a) + LazyTensor.from_numpy(b))
                                     * LazyTensor.from_numpy(c)).relu())

        def traced():
            return chain(a, b, c)

        np.testing.assert_allclose(traced(), rebuild())          # also warms both paths
        calls = max(3, int(2e6 // (n * n)))
        jit_t, reb_t = [], []
        for trial in range(TRIALS):
            order = [(traced, jit_t), (rebuild, reb_t)]
            for fn, out in (order if trial % 2 else order[::-1]):
                out.append(per_call_ms(fn, calls))
        j, r = float(np.median(jit_t)), float(np.median(reb_t))
        print(f"{n:>6} {n * n:>11,} {r:>11.3f} {j:>9.3f} {r - j:>9.3f} {r / j:>7.2f}x")


if __name__ == "__main__":
    main()
