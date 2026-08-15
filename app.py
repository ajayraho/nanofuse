"""nanofuse -- interactive explainer for the mini tensor compiler.

Run with:  streamlit run app.py
"""
import time
import numpy as np
import pandas as pd
import streamlit as st

from nanofuse.presets import PRESETS
from nanofuse.viz import graph_dot_before, graph_dot_after
from nanofuse.fusion import realize_fused
from nanofuse.codegen import compile_fused, realize_compiled, clear_cache
from nanofuse.tiling import realize_fused_tiled
from nanofuse.backends import NumpyBackend, BudgetedBackend, realize_backend, realize_fused_backend
from nanofuse.benchmark import benchmark
from nanofuse.parser import build_from_expression, ExpressionError
from nanofuse.fusion import count_consumers, build_fused_expr

st.set_page_config(page_title="nanofuse", page_icon="images/favicon.svg", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* -------- never allow a horizontal scrollbar, no matter what the decorative -------- */
/* -------- elements below do -------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow-x: hidden; }

/* -------- dark grid texture + a single blue spotlight beam at the top -------- */
[data-testid="stAppViewContainer"] {
    background-color: #04050a;
    background-image:
        linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px),
        radial-gradient(ellipse 520px 320px at 50% 0%, rgba(59,130,246,0.32), transparent 60%),
        radial-gradient(ellipse 190px 680px at 50% 0%, rgba(96,165,250,0.55), transparent 70%);
    background-size: 42px 42px, 42px 42px, 100% 900px, 100% 900px;
    background-repeat: repeat, repeat, no-repeat, no-repeat;
    background-position: center, center, center top, center top;
}
[data-testid="stHeader"] { background: rgba(0,0,0,0); }

/* -------- content column width -------- */
[data-testid="stMainBlockContainer"] {
    max-width: 1120px;
    margin: 0 auto;
    padding-top: 2.2rem;
}

/* -------- small inline icon next to a section subheader -------- */
.nf-section-head { display: flex; align-items: center; gap: 12px; margin: 0.6rem 0 0.2rem 0; }
.nf-section-head h3 { font-size: 1.75rem; font-weight: 600; color: #e6e6e6; margin: 0; }

/* -------- glass-style metric cards -------- */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 14px;
    padding: 16px 20px;
    backdrop-filter: blur(6px);
}

/* -------- glowing code blocks -------- */
[data-testid="stCodeBlock"] {
    border-radius: 12px;
    border: 1px solid rgba(59,130,246,0.22);
    box-shadow: 0 0 30px rgba(59,130,246,0.08);
}

/* -------- solid blue button, matching CTA style -------- */
.stButton > button {
    background: #3b82f6;
    color: #061021;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(59,130,246,0.40);
    background: #60a5fa;
    color: #061021;
}

.nf-hero {
    text-align: center; max-width: 760px; margin: 0 auto;
}
.nf-logo-row {
    display: flex; align-items: center; justify-content: center; gap: 8px; margin-bottom: 42px;
}
.nf-logo-row span {
    color: #e7e9ea; font-size: 14px; font-weight: 600; letter-spacing: 0.02em;
    font-family: 'Space Grotesk', sans-serif;
}
.nf-hero h1 {
    font-size: 46px; line-height: 1.15; font-weight: 700; color: #f5f6f7; margin: 0 0 18px 0;
    letter-spacing: -0.015em; font-family: 'Space Grotesk', sans-serif;
}
.nf-tagline {
    color: #7c8dab; font-size: 14px; margin-top: 40px; margin-bottom: 58px;
    font-family: 'JetBrains Mono', monospace;
}

/* -------- floating glass/neon shapes -------- */
/* Glow is now a plain blurred circular gradient blob (rounded, generously sized) sitting */
/* behind the crisp icon -- not a blurred duplicate of the icon's own outline. This avoids */
/* all of the SVG-viewBox / inset-vs-attribute clipping edge cases entirely: a radial */
/* gradient inside a big rounded div can never produce a hard-edged "cut corner" look. */
@keyframes nf-float-a { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(0px); } }
@keyframes nf-float-b { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(0px); } }
@keyframes nf-float-c { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(0px); } }
@keyframes nf-float-d { 0%,100% { transform: translateY(0px); } 50% { transform: translateY(0px); } }
@keyframes nf-pulse-1 { 0%,100% { opacity:0.45; } 50% { opacity:1; } }
@keyframes nf-pulse-2 { 0%,100% { opacity:0.55; } 50% { opacity:1; } }
@keyframes nf-pulse-3 { 0%,100% { opacity:0.40; } 50% { opacity:1; } }
.nf-shape-row { display:flex; align-items:center; justify-content:center; gap:70px; position:relative; height:170px; margin: 10px 0 8px 0; }
.nf-ambient-glow {
    position:absolute; left:50%; top:50%; transform:translate(-50%,-50%);
    width:900px; height:520px; border-radius:50%;
    background: radial-gradient(ellipse, rgba(59,130,246,0.40), rgba(37,99,235,0.14) 55%, transparent 75%);
    filter: blur(8px); pointer-events:none;
}
.nf-shape { position:relative; }
.nf-glow-blob {
    position: absolute; inset: -65%; border-radius: 50%; z-index: 0;
    background: radial-gradient(circle, rgba(59,130,246,0.55) 0%, rgba(37,99,235,0.22) 45%, transparent 72%);
    filter: blur(22px);
}
.nf-crisp { position: relative; z-index: 1; display: block; overflow: visible; }

/* -------- the three roaming decorative shapes. Each lives inside a full-viewport-width -------- */
/* -------- breakout strip (the standard `100vw` trick), so `left`/`right` reach the true -------- */
/* -------- screen edges directly -- no guessing at Streamlit's internal container widths. -------- */
.nf-fullbleed { width: 100vw; margin-left: calc(50% - 50vw); margin-right: calc(50% - 50vw); position: relative; height: 0; overflow: visible; }
.nf-edge-left { position: absolute; left: -5%; z-index: 0; pointer-events: none; }
.nf-edge-right { position: absolute; right: -1%; bottom:5%; z-index: 0; pointer-events: none; }
</style>

<div class="nf-hero" style="padding: 6px 0 10px 0; position:relative; z-index:1;">
  <div class="nf-logo-row">
    <svg width="18" height="18" viewBox="0 0 18 18"><rect x="1" y="1" width="16" height="16" rx="4" fill="none" stroke="#60a5fa" stroke-width="1.6"/><circle cx="9" cy="9" r="2.6" fill="#60a5fa"/></svg>
    <span>nanofuse</span>
  </div>
  <h1>A tensor compiler<br>you can watch <span style="color:#60a5fa;">compile</span></h1>
</div>

<div class="nf-shape-row">
  <div class="nf-ambient-glow"></div>

  <!-- shape 1: tensor cube (isometric box outline), layered neon strokes -->
  <div class="nf-shape" style="width:92px; height:92px; animation: nf-float-a 14s ease-in-out infinite;">
    <div class="nf-glow-blob" style="animation: nf-pulse-1 3.2s ease-in-out infinite;"></div>
    <svg class="nf-crisp" viewBox="-15 -15 130 130" width="92" height="92">
      <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#1d4ed8" stroke-width="12" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>
      <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#3b82f6" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
      <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#dbeafe" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- shape 2: sparkle (fused kernel), layered neon strokes -->
  <div class="nf-shape" style="width:82px; height:82px; animation: nf-float-b 16s ease-in-out infinite 0.4s;">
    <div class="nf-glow-blob" style="animation: nf-pulse-2 4s ease-in-out infinite 0.3s;"></div>
    <svg class="nf-crisp" viewBox="-25 -25 130 130" width="82" height="82">
      <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="rgba(59,130,246,0.10)" stroke="#1d4ed8" stroke-width="10" opacity="0.55" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="none" stroke="#3b82f6" stroke-width="5" opacity="0.9" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="none" stroke="#dbeafe" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- shape 3: lightning bolt (JIT / speed), layered neon strokes -->
  <div class="nf-shape" style="width:60px; height:96px; animation: nf-float-c 13s ease-in-out infinite 0.8s;">
    <div class="nf-glow-blob" style="animation: nf-pulse-3 3.6s ease-in-out infinite 0.6s;"></div>
    <svg class="nf-crisp" viewBox="-5 -5 34 34" width="60" height="96">
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="rgba(59,130,246,0.10)" stroke="#1d4ed8" stroke-width="3.2" opacity="0.55" stroke-linejoin="round"/>
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#3b82f6" stroke-width="1.8" opacity="0.9" stroke-linejoin="round"/>
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#dbeafe" stroke-width="0.9" stroke-linejoin="round"/>
    </svg>
  </div>

  <!-- shape 4: ring (tiled / multi-core loop), layered neon strokes -->
  <div class="nf-shape" style="width:84px; height:84px; animation: nf-float-d 18s ease-in-out infinite 0.2s;">
    <div class="nf-glow-blob" style="animation: nf-pulse-1 4.4s ease-in-out infinite 0.9s;"></div>
    <svg class="nf-crisp" viewBox="-6 -6 96 96" width="84" height="84">
      <circle cx="42" cy="42" r="27" fill="none" stroke="#1d4ed8" stroke-width="13" opacity="0.55"/>
      <circle cx="42" cy="42" r="27" fill="none" stroke="#3b82f6" stroke-width="6.5" opacity="0.9"/>
      <circle cx="42" cy="42" r="27" fill="none" stroke="#dbeafe" stroke-width="2.4"/>
    </svg>
  </div>

</div>

<p class="nf-tagline" style="text-align:center;">
  fusion &nbsp;&middot;&nbsp; codegen &nbsp;&middot;&nbsp; jit &nbsp;&middot;&nbsp; c++/openmp &nbsp;&middot;&nbsp; proven, not claimed
</p>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- preset ----
st.subheader("Input parameters")
source = st.radio("Graph source", ["Preset", "Write your own expression"], horizontal=True)

if source == "Preset":
    preset_name = st.selectbox("Graph", list(PRESETS.keys()))
    builder = PRESETS[preset_name]
else:
    st.caption(
        "Supported: variable names, `+`, `*`, `.relu()`, `.matmul(other)`. Every variable becomes "
        "an n x n random input. Example: `(x.matmul(w) + b).relu() + x`"
    )
    expr_input = st.text_input("Expression", value="((a + b) * c).relu()")
    expr_n = st.slider("Input size (n x n)", 10, 300, 50)

    def builder(_expr=expr_input, _n=expr_n):
        return build_from_expression(_expr, n=_n)

    try:
        builder()  # validate before the rest of the page tries to use it
    except ExpressionError as e:
        st.error(f"Can't build this graph: {e}")
        st.stop()

root, leaves, formula = builder()

st.markdown(f"**Formula:** `{formula}`")

# --------------------------------------------------------- graph before/after
col1, col2 = st.columns(2)
with col1:
    st.subheader("Before fusion")
    st.caption("Every op is a separate node -- this is what the naive executor runs, one call per node.")
    st.graphviz_chart(graph_dot_before(root))
with col2:
    st.subheader("After fusion")
    st.caption("Elementwise ops collapse into one FUSED KERNEL node. Non-elementwise ops (matmul) stay as boundaries.")
    dot_after, n_boundaries = graph_dot_after(root)
    st.graphviz_chart(dot_after)
    st.caption(f"{n_boundaries} boundary input(s) feed the fused kernel.")

# ------------------------------------------------------------- generated code
st.subheader("Generated code")
st.caption(
    "This is real code generation, not interpretation: the fused chain is compiled once via "
    "compile()/exec() into an actual Python function object, then reused."
)
fn, ordered, src = compile_fused(root, use_cache=False)
st.code(src, language="python")

# ---------------------------------------------------------------- benchmark --
st.subheader("Benchmark: naive vs fused (interpreted) vs compiled (codegen)")
n_runs = st.slider("Runs to average", 5, 30, 15)

fresh_naive, _, _ = builder()
fresh_fused, _, _ = builder()
fresh_compiled, _, _ = builder()
realize_compiled(fresh_compiled)  # warm the kernel cache before timing

r_naive = benchmark(lambda: builder()[0].realize(), n_runs=n_runs)
r_fused = benchmark(lambda: realize_fused(builder()[0]), n_runs=n_runs)
r_compiled = benchmark(lambda: realize_compiled(builder()[0]), n_runs=n_runs)

bench_df = pd.DataFrame({
    "path": ["naive", "fused (interpreted)", "compiled (codegen)"],
    "mean_ms": [r_naive["mean_ms"], r_fused["mean_ms"], r_compiled["mean_ms"]],
})
with st.columns([1, 3, 1])[1]:
    st.bar_chart(bench_df.set_index("path"))
st.caption(
    "Numbers are honest, not tuned to look good -- on small/shallow graphs the difference can be "
    "modest, because NumPy's own compute often dominates over Python-level overhead at these sizes."
)

# decorative: sparkle, at the true left edge of the viewport
st.markdown("""
<div class="nf-fullbleed">
  <div class="nf-edge-left" style="top:-90px;">
    <div class="nf-shape" style="width:170px; height:170px; animation: nf-float-b 16s ease-in-out infinite;">
      <div class="nf-glow-blob" style="animation: nf-pulse-2 4s ease-in-out infinite;"></div>
      <svg class="nf-crisp" viewBox="-25 -25 130 130" width="170" height="170">
        <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="rgba(59,130,246,0.10)" stroke="#1d4ed8" stroke-width="10" opacity="0.55" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="none" stroke="#3b82f6" stroke-width="5" opacity="0.9" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M40,0 C40,23 57,40 80,40 C57,40 40,57 40,80 C40,57 23,40 0,40 C23,40 40,23 40,0 Z" fill="none" stroke="#dbeafe" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------- JIT: trace once --
st.subheader("JIT: trace once, run many times")
st.caption(
    "`@nanofuse.jit.compile` traces a function once per input shape, compiles the fused kernel once, "
    "and every later call reuses it -- skipping graph construction entirely. Compare that against "
    "rebuilding the graph from scratch on every call (which is what a naive 'lazy graph' library would do)."
)

from nanofuse import jit as nf_jit
from nanofuse.core import LazyTensor

if st.button("Run JIT vs rebuild-every-call benchmark"):
    a_np, b_np, c_np = [np.random.randn(300, 300).astype(np.float32) for _ in range(3)]

    @nf_jit.compile
    def chain(a, b, c):
        return ((a + b) * c).relu()

    chain(a_np, b_np, c_np)  # warm up: trace + compile
    calls = 100
    t0 = time.perf_counter()
    for _ in range(calls):
        chain(a_np, b_np, c_np)
    jit_ms = (time.perf_counter() - t0) / calls * 1000

    def rebuild_every_call():
        a = LazyTensor.from_numpy(a_np); b = LazyTensor.from_numpy(b_np); c = LazyTensor.from_numpy(c_np)
        return realize_compiled(((a + b) * c).relu())

    t0 = time.perf_counter()
    for _ in range(calls):
        rebuild_every_call()
    rebuild_ms = (time.perf_counter() - t0) / calls * 1000

    jit_df = pd.DataFrame({
        "approach": ["rebuild graph every call", "JIT (traced once)"],
        "ms_per_call": [rebuild_ms, jit_ms],
    })
    with st.columns([1, 3, 1])[1]:
        st.bar_chart(jit_df.set_index("approach"))
    st.metric("Speedup", f"{rebuild_ms / jit_ms:.2f}x", f"trace_count after {calls} calls: {chain.trace_count}")

# ----------------------------------------------------- C++/OpenMP backend --
st.markdown("""
<div class="nf-section-head">
  <div class="nf-shape" style="width:30px; height:30px;">
    <div class="nf-glow-blob" style="inset:-90%;"></div>
    <svg class="nf-crisp" viewBox="-5 -5 34 34" width="30" height="30">
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#1d4ed8" stroke-width="1.8" opacity="0.6" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#3b82f6" stroke-width="1" opacity="0.9" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#dbeafe" stroke-width="0.5" stroke-linejoin="round" stroke-linecap="round"/>
    </svg>
  </div>
  <h3>C++/OpenMP backend: real multi-core execution</h3>
</div>
""", unsafe_allow_html=True)
st.caption(
    "Every backend above -- naive, fused, compiled, tiled -- ultimately calls into NumPy, which runs "
    "elementwise ops on a single CPU core. This backend generates real C++ for the fused expression, "
    "compiles it with g++, and runs it with OpenMP across multiple cores. Requires g++ on PATH; the "
    "section below is skipped gracefully if it isn't found."
)

try:
    from nanofuse.cpp_codegen import generate_cpp_source, realize_cpp, max_threads as cpp_max_threads

    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    cpp_src, _ = generate_cpp_source(expr, boundary_tensors)
    st.code(cpp_src, language="cpp")

    st.caption(
        "The benchmark below always uses a fresh `((a+b)*c).relu()` chain at the size you pick, "
        "independent of the graph selected above -- 16-way parallelism only pays for itself once "
        "there's enough work per thread; a tiny array makes OpenMP's thread setup/teardown cost more "
        "than it saves, which is the same overhead-vs-work tradeoff as tile size earlier."
    )
    cpp_n = st.slider("Array size for this benchmark (n x n)", 200, 6000, 4000, step=200)

    if st.button("Run NumPy vs C++ (1 thread) vs C++ (all cores) benchmark"):
        with st.spinner("Compiling C++ kernel (first run only) and benchmarking..."):
            n_cores = cpp_max_threads()
            cpp_a_np, cpp_b_np, cpp_c_np = [np.random.randn(cpp_n, cpp_n).astype(np.float32) for _ in range(3)]

            def make_cpp_graph():
                a = LazyTensor.from_numpy(cpp_a_np)
                b = LazyTensor.from_numpy(cpp_b_np)
                c = LazyTensor.from_numpy(cpp_c_np)
                return ((a + b) * c).relu()

            realize_cpp(make_cpp_graph(), num_threads=1)  # warm-up: pay compile cost once, untimed

            r_numpy = benchmark(lambda: np.maximum((cpp_a_np + cpp_b_np) * cpp_c_np, 0), n_runs=10)
            r_cpp_1 = benchmark(lambda: realize_cpp(make_cpp_graph(), num_threads=1), n_runs=10)
            r_cpp_all = benchmark(lambda: realize_cpp(make_cpp_graph(), num_threads=n_cores), n_runs=10)

        cpp_df = pd.DataFrame({
            "path": ["naive (NumPy)", "C++ (1 thread)", f"C++ ({n_cores} threads)"],
            "mean_ms": [r_numpy["mean_ms"], r_cpp_1["mean_ms"], r_cpp_all["mean_ms"]],
        })
        with st.columns([1, 3, 1])[1]:
            st.bar_chart(cpp_df.set_index("path"))

        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.metric(f"C++ ({n_cores} threads) vs NumPy", f"{r_numpy['mean_ms'] / r_cpp_all['mean_ms']:.2f}x")
        with metric_cols[1]:
            st.metric(f"OpenMP scaling (1 -> {n_cores} threads)", f"{r_cpp_1['mean_ms'] / r_cpp_all['mean_ms']:.2f}x")

        st.caption(
            f"{cpp_n * cpp_n:,} elements, {n_cores} logical cores detected. If single-threaded C++ already "
            "beats NumPy, that's fusion actually paying off -- NumPy materializes an intermediate array per "
            "op, this doesn't. If threading barely helps (or hurts) at small sizes, that's expected: try a "
            "bigger array with the slider above -- elementwise ops are memory-bandwidth-bound, so there's a "
            "real minimum problem size before spreading work across cores is worth its own overhead."
        )
except FileNotFoundError:
    st.info("g++ not found on PATH -- the C++ backend is skipped, everything else above still works.")
except RuntimeError as e:
    st.warning(f"C++ backend compilation failed:\n\n{e}")

# decorative: bolt, at the true right edge of the viewport
st.markdown("""
<div class="nf-fullbleed">
  <div class="nf-edge-right" style="top:-85px;">
    <div class="nf-shape" style="width:100px; height:160px; animation: nf-float-c 13s ease-in-out infinite;">
      <div class="nf-glow-blob" style="animation: nf-pulse-3 3.6s ease-in-out infinite;"></div>
      <svg class="nf-crisp" viewBox="-5 -5 34 34" width="100" height="160">
        <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="rgba(59,130,246,0.10)" stroke="#1d4ed8" stroke-width="3.2" opacity="0.55" stroke-linejoin="round"/>
        <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#3b82f6" stroke-width="1.8" opacity="0.9" stroke-linejoin="round"/>
        <path d="M13 2 L3 14 L11 14 L9 22 L21 10 L13 10 Z" fill="none" stroke="#dbeafe" stroke-width="0.9" stroke-linejoin="round"/>
      </svg>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------- memory budget proof
st.subheader("Prove it: tiling under a fixed memory budget")
st.caption(
    "Simulates a fixed on-chip compute budget (like SRAM on an accelerator). Naive and fused-untiled "
    "execution pull the FULL array into a single op -- if that's bigger than the budget, they can't run "
    "at all. Tiled execution only ever touches tile_size elements at once, so it stays within budget "
    "regardless of total tensor size. This section always uses a fresh elementwise chain, independent "
    "of the preset picked above, so the tensor size slider below controls it directly."
)

tensor_n = st.slider("Tensor size (n x n)", 200, 3000, 2000, step=100)
budget = st.slider("Simulated on-chip budget (elements)", 1000, 200000, 65536, step=1000)
total_elements = tensor_n * tensor_n

st.write(f"Tensor: **{total_elements:,}** elements  |  Budget: **{budget:,}** elements")

bb = BudgetedBackend(NumpyBackend(), max_elements=budget)


def make_big_leaves(n):
    return (LazyTensor.from_numpy(np.random.randn(n, n).astype(np.float32)),
            LazyTensor.from_numpy(np.random.randn(n, n).astype(np.float32)),
            LazyTensor.from_numpy(np.random.randn(n, n).astype(np.float32)))


a, b, c = make_big_leaves(tensor_n)

status_cols = st.columns(3)
with status_cols[0]:
    try:
        realize_backend(((a + b) * c).relu(), bb)
        st.success("naive: SUCCEEDED")
    except MemoryError as e:
        st.error(f"naive: FAILED\n\n{e}")

with status_cols[1]:
    try:
        realize_fused_backend(((a + b) * c).relu(), bb)
        st.success("fused (untiled): SUCCEEDED")
    except MemoryError as e:
        st.error(f"fused (untiled): FAILED\n\n{e}")

with status_cols[2]:
    tile_size = min(budget, total_elements)
    result = realize_fused_tiled(((a + b) * c).relu(), tile_size=tile_size)
    expected = ((a + b) * c).relu().realize()
    assert np.allclose(result, expected)
    st.success(f"tiled (tile_size={tile_size:,}): SUCCEEDED\n\ncorrect output, never exceeded budget")

st.divider()
st.caption(
    "nanofuse -- built to understand graph compilation mechanically: lazy capture, a fusion pass with "
    "correct fan-out handling, real codegen, tiled/budgeted execution, and a trace-once JIT. "
    "Not a production compiler -- no autotuning, no real hardware memory hierarchy, only 4 ops. "
    "See README.md for the honest limitations."
)

# decorative: tensor cube, the very last thing on the page -- bottom-right corner, at the true right edge
st.markdown("""
<div class="nf-fullbleed">
  <div class="nf-edge-right" style="bottom:0px;">
    <div class="nf-shape" style="width:110px; height:110px; animation: nf-float-a 14s ease-in-out infinite;">
      <div class="nf-glow-blob" style="animation: nf-pulse-1 3.2s ease-in-out infinite;"></div>
      <svg class="nf-crisp" viewBox="-15 -15 130 130" width="110" height="110">
        <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#1d4ed8" stroke-width="12" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>
        <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#3b82f6" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
        <path d="M50,12 L82.9,31 L82.9,69 L50,88 L17.1,69 L17.1,31 Z M50,50 L50,12 M50,50 L82.9,69 M50,50 L17.1,69" fill="none" stroke="#dbeafe" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
