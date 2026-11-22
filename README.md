<div align="center">

<img src="images/favicon.svg" alt="nanofuse logo" width="72" />

# nanofuse

A Tensor Graph Compiler You Can Watch Compile

[![tests](https://github.com/ajayraho/nanofuse/actions/workflows/ci.yml/badge.svg)](https://github.com/ajayraho/nanofuse/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)
![C++](https://img.shields.io/badge/C%2B%2B-OpenMP-00599C.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

*A small tensor graph compiler — lazy graph capture, a graph-partitioning and fusion pass, code generation (Python, and C++/OpenMP), tiled execution under a simulated memory budget, and a trace-once JIT — with a Streamlit app that shows each stage on a graph you choose or type.*

[**Why this project**](#why-this-project) •
[**What's implemented**](#whats-implemented-nanofuse) •
[**Measured results**](#measured-results) •
[**Testing**](#testing) •
[**Limitations**](#limitations) •
[**Running it locally**](#running-it-locally)

<br />

---
<img src="images/main.png" alt="nanofuse landing page" width="700" />

<img src="images/complete.gif" alt="Live walkthrough of the app" width="720" />

</div>

---

```bash
pip install -e ".[app]"
streamlit run app.py
```

The package is also usable directly, no app required:

```python
import numpy as np
from nanofuse import jit

@jit.compile
def forward(x, w, b):
    return (x.matmul(w) + b).relu()

x = np.random.randn(64, 128).astype(np.float32)
w = np.random.randn(128, 128).astype(np.float32)
b = np.random.randn(64, 128).astype(np.float32)
out = forward(x, w, b)   # first call per input-shape signature traces + compiles;
                         # later calls with the same shapes reuse the cached plan
```

## Why this project

Most ML projects call an API or fine-tune a model. This one builds a layer underneath: how a graph compiler turns `(a + b) * c` into an execution plan, which nodes can and cannot be fused and why, what "compile" means (generating a new executable artifact rather than re-walking a plan), and where fusion actually saves time — in this project, only once the generated code makes a single pass over memory (the C++ backend). It is a learning implementation, not a competitor to XLA, TorchInductor or TVM.

## What's implemented (`nanofuse/`)

- **`core.py`** — `LazyTensor`: `+`, `-`, `*`, unary `-`, scalars, `.relu()` and `.matmul()` build a DAG instead of computing. Four primitive ops (ADD, MUL, RELU, MATMUL); subtraction and scalars are expressed with them. Shapes are checked when the graph is built: elementwise operands must have identical shapes (no broadcasting) and `matmul` needs compatible 2-D operands. Includes the naive executor (one NumPy call per node), which frees each intermediate once its last consumer has run.
- **`fusion.py`** — the fusion pass. `partition()` splits the *whole* graph into groups: each maximal tree of elementwise ops becomes one fused kernel, and each `matmul` is a group of its own, so chains below a `matmul` are fused too. A node consumed more than once is computed once and becomes a boundary (never recomputed). Fused groups are capped at 64 levels deep, which bounds the generated code and lets arbitrarily deep graphs run. `canonicalize()` numbers each group's inputs in a fixed walk order and builds a structural key such as `('mul', ('add', ('leaf', 0), ('leaf', 1)), ('leaf', 2))`.
- **`codegen.py`** — each fused group becomes Python source (`def _fused_kernel(v0, v1, v2): return np.maximum(((v0 + v1) * v2), 0)`), compiled once with `compile()`/`exec()` and cached. The source is generated from the canonical key alone, so two groups with the same key can always share a kernel. The generated function still makes one NumPy call (and one temporary array) per op: it removes the per-call tree walk, not memory traffic.
- **`cpp_codegen.py`** — the same groups emitted as C++ with an OpenMP `parallel for` loop, compiled with `g++`, loaded with `ctypes`. This is the backend that fuses at the memory level (one read of each input, one write of the output, no temporaries) and the one that uses several cores for elementwise work. Every array is checked (count, dtype, contiguity, element count) before the call into C, and compiled libraries are cached on disk by source hash (`~/.cache/nanofuse`, overridable with `NANOFUSE_CACHE_DIR`).
- **`jit.py`** — `@nanofuse.jit.compile` traces a function once per input-shape signature (one cached plan per signature), and later calls run only the plan's kernels: no graph construction, topological sort or fusion analysis. Constants created inside the function are supported; inputs are converted to contiguous float32.
- **`tiling.py`** — evaluates each fused group on `tile_size`-element slices, interpreted or through the compiled kernel. Optionally runs every per-tile op through a backend, so a `BudgetedBackend` enforces the size limit instead of it being assumed.
- **`backends.py`** — `NumpyBackend`, `LoopBackend` (non-vectorized, standing in for hardware without vector units) and `BudgetedBackend`, which refuses any op whose arrays exceed a fixed element count — a simple model of a small fast memory.
- **`viz.py`** — Graphviz DOT of the graph before fusion (one node per op) and after (one node per fused kernel or `matmul`).
- **`presets.py`** — three example graphs: an elementwise chain, a residual block (`relu(x @ w + b) + x`), and a diamond (a shared subgraph consumed twice).
- **`parser.py`** — builds a graph from a typed expression such as `(x.matmul(w) + b).relu() - 0.5 * x`, with a restricted AST walker (no `eval()`): only names, numeric constants, `+`, `-`, `*`, unary `-`, `.relu()` and `.matmul(other)` are accepted.

`app.py` is the Streamlit front-end.

## Screenshots

<img src="images/next.gif" alt="Live walkthrough of the app" width="720" />

**Elementwise chain — before and after fusion.** `((a + b) * c).relu()`: four op nodes collapse into one fused kernel with three inputs.

<img src="images/elemental.png" alt="Elementwise chain, before and after fusion graphs" width="700" />

**Residual block.** `relu(x @ w + b) + x`: `matmul` is not elementwise, so it stays a separate step; the bias-add, relu and residual-add fuse into one kernel after it.

<img src="images/residual.png" alt="Residual block preset, matmul as a fusion boundary" width="700" />

**Fusion on both sides of a `matmul`.** `((x + b).relu().matmul(w) + c).relu()`: the chain feeding the `matmul` and the chain after it each become their own fused kernel — the whole graph is partitioned, not just the part at the root.

<img src="images/multi_kernel.png" alt="Two fused kernels separated by a matmul" width="700" />

**Generated Python code** for a fused kernel.

<img src="images/generated_code.png" alt="Generated Python source for the fused kernel" width="700" />

**Naive vs fused (interpreted) vs compiled (codegen)** in the app. All three paths make the same NumPy calls, so at these sizes they land close together.

<img src="images/naive_vs_fused.png" alt="Benchmark bar chart: naive vs fused vs compiled" width="700" />

**JIT vs rebuilding the graph every call** in the app (see [measured results](#measured-results) for a size sweep).

<img src="images/jit.png" alt="JIT vs rebuild-every-call benchmark" width="700" />

**Generated C++/OpenMP source** for the same fused kernel.

<img src="images/cpp_openmp_code.png" alt="Generated C++ source with OpenMP pragma" width="700" />

**C++/OpenMP benchmark** in the app: 16 M elements on a 16-logical-core Windows desktop (MinGW g++). One thread of fused C++ is 3.12x faster than NumPy; 16 threads add another 1.82x (about 5.7x over NumPy in total).

<img src="images/cpp_openmp_result.png" alt="C++/OpenMP benchmark results" width="700" />

**Tiling under a simulated memory budget.** All three strategies run through the same `BudgetedBackend`; the untiled ones are refused, the tiled one passes every check.

<img src="images/tiling.png" alt="Memory-budget demonstration" width="700" />

## Measured results

Every number below comes from a script in this repository; run it on your own machine to reproduce. Each script prints the machine description, warms up first, uses fixed pre-generated inputs, and reports medians. Figures below: Ubuntu 22.04 VM, 2 logical CPUs, Python 3.10, NumPy 2.2, g++ 11.4.

**C++/OpenMP backend** — `python bench_cpp.py`, `((a + b) * c).relu()` on 16 M float32 elements:

| path | median | vs NumPy |
|---|---|---|
| NumPy (one temporary array per op, 1 core) | 44.5 ms | 1.00x |
| C++ fused, 1 thread | 19.5 ms | 2.28x |
| C++ fused, 2 threads | 11.1 ms | 4.02x |

A second run gave 1.93x (1 thread) and 3.08x (2 threads); timings on a shared VM vary by roughly ±15%. The 1-thread row is the cleanest evidence of fusion paying off: same core count, but one pass over memory instead of three separate ops that each write a full temporary array. Thread scaling is limited because elementwise ops are memory-bandwidth-bound: 1.6–1.8x on 2 cores here, and only 1.82x from 1 to 16 threads on a 16-logical-core Windows desktop, where the app measured 1-thread C++ at 3.12x over NumPy (screenshot above).

**JIT** — `python bench_jit.py`, per-call median, trace-once vs rebuilding the graph every call (both use the same compiled kernel):

| n×n | rebuild | JIT | saved per call | speedup |
|---|---|---|---|---|
| 32×32 | 0.026 ms | 0.005 ms | 0.022 ms | 5.6x |
| 300×300 | 0.090 ms | 0.062 ms | 0.028 ms | 1.5x |
| 1000×1000 | 0.962 ms | 0.828 ms | 0.134 ms | 1.2x |
| 3000×3000 | 19.4 ms | 18.6 ms | 0.741 ms | 1.04x |

The JIT removes a roughly fixed Python cost per call, so the relative win is large for small arrays and fades for large ones.

**Tiling** — `python bench_tiling.py`, 4 M elements: the best tile size (65,536 elements in both runs) was roughly break-even with untiled execution (0.77x and 1.06x of untiled speed in two runs), and tiles of 256 elements were 7–9x slower because of per-tile Python overhead. Here tiling is what lets the computation respect the memory budget, not a speed optimization.

**Codegen vs interpretation:** on shallow graphs the compiled Python kernel and the interpreted fused path are close, because both make the same NumPy calls; the difference is the per-call tree walk. The notebook's `LoopBackend` experiment showed the same thing from the other side: fusing without generating code can even be slower than naive execution.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite (in `tests/`) checks every executor (naive, fused, compiled, tiled, budgeted, C++) against a plain-NumPy reference on every preset, and has regression tests for problems found during review: kernel-cache collisions between expressions with the same structure, shape mismatches (including at the C++ boundary), JIT constants and multiple input shapes, deep graphs, release of intermediates, and that the budget is enforced on every tiled op. C++ tests are skipped if `g++` is not on `PATH`. CI runs the suite on Ubuntu with Python 3.9 and 3.12.

## Limitations

- Four primitive ops, float32 only, forward pass only (no autodiff).
- No broadcasting: elementwise operands must have identical shapes (scalars are expanded to full arrays).
- Fusion covers elementwise ops only; no fusion across `matmul`, reductions or convolutions.
- Hand-picked constants instead of autotuning (tile size, 64-level cap on fused-kernel depth).
- The memory budget is a single element count, not a model of real caches or SRAM.
- The C++ backend needs `g++` with OpenMP; the JIT keeps one cached plan per input-shape signature, with no eviction.

## Running it locally

```bash
pip install -e ".[app]"     # nanofuse + Streamlit + pandas
streamlit run app.py
```

The C++/OpenMP section needs `g++` with OpenMP on `PATH`; without it, that benchmark is skipped and everything else still works.

`tensor_compiler.ipynb` is the original step-by-step notebook this project grew out of. It predates the package and is kept as a record of the build process; the package and its tests are the reference implementation.

## Files

- `app.py` — the Streamlit app
- `nanofuse/` — the library
- `tests/` — the pytest suite
- `bench_cpp.py`, `bench_jit.py`, `bench_tiling.py` — reproducible benchmarks (shared helpers in `bench_common.py`)
- `images/` — screenshots and the favicon
- `tensor_compiler.ipynb` — the original notebook
