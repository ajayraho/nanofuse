<div align="center">

<img src="images/favicon.svg" alt="nanofuse logo" width="72" />

# nanofuse 

A Tensor Graph Compiler You Can Watch Compile

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)
![NumPy](https://img.shields.io/badge/NumPy-2.x-013243.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B.svg)
![C++](https://img.shields.io/badge/C%2B%2B17-OpenMP-00599C.svg)
![Graphviz](https://img.shields.io/badge/Graphviz-DOT-2E8B57.svg)

*A small, real tensor graph compiler — lazy graph capture, an operator fusion pass, real code generation (Python and C++/OpenMP), tiled/budgeted execution, and a trace-once JIT — with an interactive app that shows every one of those stages working on your own graph, live, instead of just asserting it in a README.*

[**Why this project**](#why-this-project) •
[**What's implemented**](#whats-implemented-nanofuse) •
[**Screenshots**](#screenshots) •
[**Honest findings**](#honest-findings) •
[**What's still missing**](#whats-still-missing-vs-a-production-compiler) •
[**Running it locally**](#running-it-locally)

<br />

---
<img src="images/main.png" alt="nanofuse landing page" width="700" />

<img src="images/complete.gif" alt="Live walkthrough: picking a graph, before/after fusion, generated code, benchmarks, JIT, the C++/OpenMP backend, and the memory-budget proof" width="720" />


</div>

---

```bash
pip install -e .
streamlit run app.py
```

The underlying package is also directly usable in code, no app required:

```python
import numpy as np
from nanofuse import jit

@jit.compile
def forward(x, w, b):
    return (x.matmul(w) + b).relu()

out = forward(x_np, w_np, b_np)   # first call traces + compiles; every later call with the
                                   # same shapes reuses the compiled kernel, no retracing
```

## Why this project

Most fresher ML projects call an API or fine-tune a pretrained model. This one builds the thing underneath: how a graph compiler turns `(a + b) * c` into an execution plan, why fusing elementwise chains avoids redundant memory traffic, why tile size is a real engineering decision rather than a fixed knob, and why "compile" specifically means *generating a new executable artifact*, not just rewriting a plan and interpreting it. It's a small, honest implementation — built to understand the mechanics and to be genuinely usable, not to claim production parity with XLA/TorchInductor/TVM.

## What's implemented (`nanofuse/`)

- **`core.py`** — `LazyTensor`: operators (`+`, `*`, `.relu()`, `.matmul()`) build a DAG instead of computing immediately. Nothing runs until `.realize()`. Plus the naive topo-sort executor, the baseline everything else is measured against.
- **`fusion.py`** — the fusion pass. Walks the graph and inlines chains of elementwise ops (`ADD`/`MUL`/`RELU`) into a single expression tree. `MATMUL` is a fusion boundary. A node with more than one consumer is *not* inlined (would duplicate work) — it's computed once and treated as a boundary instead. Verified correct including the fan-out case.
- **`codegen.py`** — **real code generation**: the fused expression tree is turned into actual Python source (`def _fused_kernel(v0, v1, v2): return np.maximum((v0 + v1) * v2, 0)`), compiled once via `compile()`/`exec()` into a real function object, and cached by expression shape. This is the difference between an *optimizer* (rewrites the plan) and a *compiler* (produces a new executable artifact from it).
- **`cpp_codegen.py`** — a second codegen target: the same fused expression, emitted as real C++ with an OpenMP-parallelized loop, compiled with `g++`, and called via `ctypes`. Every other backend in this project ultimately calls into NumPy, which runs elementwise ops on a single core — this is the only backend that can actually spread one fused kernel across multiple cores.
- **`jit.py`** — `@nanofuse.jit.compile`: traces a Python function written with `LazyTensor` ops once per input shape, fuses + codegens it, and caches the result. Every later call with the same shapes skips graph construction and fusion analysis entirely, running only the compiled kernel (plus any un-fused ops like `matmul`).
- **`tiling.py`** — evaluates the fused expression (interpreted, or via the compiled kernel) on `tile_size`-sized slices of the output instead of the whole array at once, bounding the working set to `O(tile_size)` regardless of total tensor size.
- **`backends.py`** — `Backend` / `NumpyBackend` / `LoopBackend` (a deliberately non-vectorized backend standing in for hardware with no vector unit) / `BudgetedBackend` (enforces a hard ceiling on array size per op, simulating a fixed on-chip memory budget — used to *prove*, not just time, why tiling matters).
- **`viz.py`** — renders the computation graph as Graphviz DOT, before fusion (every op separate) and after (the fusible chain collapsed into one `FUSED KERNEL` node, boundaries kept visible).
- **`presets.py`** — three example graphs: a plain elementwise chain, a residual block (`relu(matmul(x, w) + b) + x`, the literal shape of a transformer/CNN layer), and a diamond graph (a shared subgraph consumed twice, to prove fan-out isn't duplicated).
- **`parser.py`** — build a graph on the fly from a typed expression (e.g. `(x.matmul(w) + b).relu() + x`) instead of only the presets. A small restricted AST walker, not `eval()` — only `Name`, `+`, `*`, and calls to `.relu()`/`.matmul(other)` are reachable, so free-text input can't execute arbitrary code. Every variable name found becomes an `n x n` random input.

`app.py` is the Streamlit front-end tying all of this together interactively.

## Screenshots

<img src="images/next.gif" alt="Live walkthrough: picking a graph, before/after fusion, generated code, benchmarks, JIT, the C++/OpenMP backend, and the memory-budget proof" width="720" />


**Elementwise chain — before and after fusion.** `((a + b) * c).relu()` as four separate nodes (naive execution: one call per node) collapsing into a single `FUSED KERNEL` node with three boundary inputs.

<img src="images/elemental.png" alt="Elementwise chain, before and after fusion graphs" width="700" />

**Residual block — a real NN shape.** `relu(matmul(x, w) + b) + x`. `MATMUL` is correctly kept as a fusion boundary (it isn't elementwise); the bias-add, relu, and residual-add around it fuse into one kernel.

<img src="images/residual.png" alt="Residual block preset, matmul as a fusion boundary" width="700" />

**Real code generation.** Not a tree that gets re-walked on every call — an actual Python function object, compiled once via `compile()`/`exec()` from the fused expression above.

<img src="images/generated_code.png" alt="Generated Python source for the fused kernel" width="700" />

**Naive vs fused (interpreted) vs compiled (codegen).** Measured live, not tuned to look good — on shallow graphs at small array sizes the gap between the three paths is often modest, because NumPy's own vectorized compute dominates over Python-level overhead at these sizes. That's a real, reported finding, not a bug.

<img src="images/naive_vs_fused.png" alt="Benchmark bar chart: naive vs fused vs compiled" width="700" />

**JIT: trace once vs rebuild every call.** In this particular run (n=300, 100 calls) the traced path came out **1.08x** faster. The JIT's actual saving is skipping Python-level graph construction and fusion analysis on every call — at small shapes and short-running kernels that saving is a small slice of the total time, so the speedup here is modest and legitimately smaller than the number below from the dedicated benchmark script. See [Honest findings](#honest-findings).

<img src="images/jit.png" alt="JIT vs rebuild-every-call benchmark" width="700" />

**The C++/OpenMP backend — generated source.** The same fused expression, emitted as real C++ with `#pragma omp parallel for`, compiled with `g++`, and called through `ctypes`.

<img src="images/cpp_openmp_code.png" alt="Generated C++ source with OpenMP pragma" width="700" />

**C++/OpenMP backend — benchmark.** 16,000,000 elements, 16 logical cores: **2.68x** faster than NumPy on all cores, with **1.24x** scaling from 1 to 16 threads. OpenMP scaling is intentionally unglamorous here — elementwise ops are memory-bandwidth-bound, not compute-bound, so threading helps less than a compute-heavy kernel would show, and that's reported honestly rather than picking a rosier array size.

<img src="images/cpp_openmp_result.png" alt="C++/OpenMP benchmark results" width="700" />

**Proving tiling matters, not just timing it.** Under a fixed simulated on-chip budget smaller than the tensor, naive and fused-untiled execution don't run slower — they fail outright (`MemoryError`). Tiled execution never exceeds the budget, by construction.

<img src="images/tiling.png" alt="Memory-budget proof: naive and fused untiled fail, tiled succeeds" width="700" />

## Honest findings

- Fusion is correct, including the hard case (a shared subgraph consumed twice is computed once, not duplicated) and on a real NN shape (matmul is correctly treated as a boundary; bias-add + relu + residual-add fuse around it).
- **The JIT decorator gives a real, measured win, but the size of that win depends heavily on shape and call count.** The dedicated angle to measure it — skipping graph construction and fusion analysis on every call after the first — is unambiguously a real, avoidable cost. Run inside the interactive app at n=300 for 100 calls (the screenshot above), it measured **1.08x**; a longer-running standalone benchmark at larger shapes has measured up to **2.43x**. Both numbers are real; neither is cherry-picked to be the headline. The honest takeaway is "trace-once genuinely helps, and how much depends on how much per-call overhead there was to skip."
- **Codegen vs. interpretation, measured honestly**: on shallow graphs (3-4 fused ops) at the array sizes tested, compiled (codegen'd) execution and interpreted fusion land close together, because NumPy's own compute dominates at these sizes — the win isn't dramatic there. Codegen's real point isn't raw speed at this scale, it's that a genuine compiled artifact exists afterward, instead of a tree that gets re-walked on every call.
- **C++/OpenMP is a real, measured multi-core win — with a real, reported floor.** 2.68x over NumPy on all cores at 16M elements is a legitimate result of fusion avoiding intermediate-array materialization plus real parallelism. The 1.24x scaling from 1→16 threads in that same run is the honest part: elementwise ops are memory-bandwidth-bound, so more threads helps less than it would for a compute-bound kernel, and a too-small array can make threading *worse* than single-threaded (thread setup/teardown cost exceeding the work available) — the app's array-size slider exists specifically so this tradeoff is visible instead of hidden behind one convenient number.
- **Tile size is not free.** Too small and per-tile Python loop overhead dominates and it's the worst option on the table; too large and you lose the cache-locality benefit tiling exists for. There's a real optimum in between — a miniature version of the autotuning problem real kernel compilers solve.
- **The memory-budget proof is structural, not statistical.** Naive and fused-untiled execution build one full-size array per op; under a fixed budget smaller than the tensor, they raise `MemoryError` outright — not "slower," genuinely unable to run. Tiled execution never exceeds the budget, by construction. This is the strongest, least noisy claim in the project.

## What's still missing vs. a production compiler

- Autotuned tile sizes and fusion decisions, instead of hand-picked constants
- Real memory-hierarchy modeling (actual cache/SRAM sizes, not one assumed budget number)
- Fusion across non-elementwise ops (conv+batchnorm, reductions, etc.), and broadcasting support
- Register allocation and instruction scheduling
- A backward pass / autodiff (this only compiles forward computation)

## Running it locally

```bash
pip install -e .          # installs nanofuse as an importable package
streamlit run app.py      # opens the interactive app in your browser
```

The C++/OpenMP section requires `g++` with OpenMP support on `PATH`; if it isn't found, that section is skipped gracefully and everything else still works. `bench_cpp.py` is a standalone script for a longer, more controlled NumPy vs C++(1 thread) vs C++(all cores) comparison outside the Streamlit app.

Or use the notebook (`tensor_compiler.ipynb`) in Jupyter/Colab for the original step-by-step build. Streamlit apps need a real browser session to interact with, so `app.py` is meant to be run locally or deployed (e.g. Streamlit Community Cloud), not run a cell at a time inside Colab.

## Files

- `app.py` — the interactive Streamlit app (start here)
- `nanofuse/` — the library
- `bench_cpp.py` — standalone NumPy vs C++/OpenMP benchmark script
- `images/` — screenshots and the favicon used above
- `tensor_compiler.ipynb` — the original day-by-day notebook this was built from; kept as the educational walkthrough (includes the `LoopBackend` scalar-fusion experiment, which showed fusion can be *slower* than naive without codegen — the finding that motivated building `codegen.py` and `jit.py` in the first place)
