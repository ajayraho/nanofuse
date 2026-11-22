"""Tile-size sweep for tiled execution of ((a + b) * c).relu().

    python bench_tiling.py

Reports the median time per tile size, for the interpreted and the compiled
tiled paths, against untiled compiled execution. Small tiles pay Python
overhead per tile; large tiles produce temporaries that no longer fit in
cache. Where (and whether) a sweet spot appears depends on the machine.
"""
import numpy as np

from nanofuse.benchmark import benchmark, rebuild_graph
from nanofuse.codegen import realize_compiled
from nanofuse.tiling import realize_fused_tiled, realize_compiled_tiled
from nanofuse.presets import elementwise_chain
from bench_common import describe_machine

N = 2000
TILES = (256, 1024, 4096, 16384, 65536, 262144, 1048576)


def main():
    print(describe_machine())
    template, _, _ = elementwise_chain(n=N)
    print(f"array: {N}x{N} = {N * N:,} float32 elements\n")
    untiled = benchmark(lambda: realize_compiled(rebuild_graph(template)), n_runs=9)["median_ms"]
    print(f"untiled compiled: {untiled:8.2f} ms\n")
    print(f"{'tile size':>10} {'interpreted ms':>15} {'compiled ms':>12}")
    best = None
    for tile in TILES:
        it = benchmark(lambda: realize_fused_tiled(rebuild_graph(template), tile_size=tile), n_runs=9)["median_ms"]
        ct = benchmark(lambda: realize_compiled_tiled(rebuild_graph(template), tile_size=tile), n_runs=9)["median_ms"]
        print(f"{tile:>10,} {it:>15.2f} {ct:>12.2f}")
        if best is None or ct < best[1]:
            best = (tile, ct)
    print(f"\nfastest compiled tile size on this machine: {best[0]:,} ({best[1]:.2f} ms, "
          f"{untiled / best[1]:.2f}x vs untiled)")


if __name__ == "__main__":
    main()
