"""Second codegen target: instead of emitting Python source (codegen.py),
emit real C++ with an OpenMP-parallelized loop, compile it into a shared
library, and call it via ctypes. Same fusion pass, same expression tree --
just a different target, the same way a real compiler can emit code for
CPU, GPU, or a specific accelerator from one IR.

ctypes (not pybind11) is a deliberate choice: pybind11 requires the compiled
extension to match the exact CPython ABI, which is a real, well-known source
of pain when compiling with MinGW-w64 against a Python built with MSVC on
Windows. ctypes sidesteps that entirely -- the compiled library only needs to
export a plain C function (via extern "C"), no Python API linkage at all.

Why C++ at all, given nanofuse already has a Python/NumPy codegen path: every
other backend in this project -- naive, fused, compiled, tiled -- runs on a
single CPU core, because it all ultimately calls into NumPy, and NumPy does
not parallelize plain elementwise ops across cores. This backend is the only
one that can actually use more than one core for the SAME fused kernel, via
OpenMP's `#pragma omp parallel for`.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import numpy as np

from .fusion import count_consumers, build_fused_expr
from .core import LazyTensor

_CPP_CACHE = {}


def _emit_cpp(expr, var_names, idx="i"):
    tag = expr[0]
    if tag == 'leaf':
        return f"{var_names[expr[1].id]}[{idx}]"
    if tag == 'add':
        return f"({_emit_cpp(expr[1], var_names, idx)} + {_emit_cpp(expr[2], var_names, idx)})"
    if tag == 'mul':
        return f"({_emit_cpp(expr[1], var_names, idx)} * {_emit_cpp(expr[2], var_names, idx)})"
    if tag == 'relu':
        return f"std::max({_emit_cpp(expr[1], var_names, idx)}, 0.0f)"
    raise ValueError(f"unknown expr tag {tag}")


def _expr_shape_key(expr):
    tag = expr[0]
    if tag == 'leaf':
        return ('leaf',)
    if tag in ('add', 'mul'):
        return (tag, _expr_shape_key(expr[1]), _expr_shape_key(expr[2]))
    if tag == 'relu':
        return (tag, _expr_shape_key(expr[1]))
    raise ValueError(f"unknown expr tag {tag}")


def generate_cpp_source(expr, boundary_tensors):
    ordered = sorted(boundary_tensors, key=lambda t: t.id)
    var_names = {t.id: f"v{i}" for i, t in enumerate(ordered)}
    body = _emit_cpp(expr, var_names)
    params = ", ".join(f"const float* {var_names[t.id]}" for t in ordered)
    src = f'''#include <omp.h>
#include <algorithm>

extern "C" {{

void fused_kernel(long n, {params}, float* out) {{
    #pragma omp parallel for
    for (long i = 0; i < n; i++) {{
        out[i] = {body};
    }}
}}

void set_num_threads(int n) {{
    omp_set_num_threads(n);
}}

int get_max_threads() {{
    return omp_get_max_threads();
}}

int get_num_procs() {{
    return omp_get_num_procs();
}}

}}
'''
    return src, ordered


def _compile_shared_lib(src, build_dir):
    is_windows = platform.system() == "Windows"
    ext = "dll" if is_windows else "so"
    src_path = os.path.join(build_dir, "kernel.cpp")
    lib_path = os.path.join(build_dir, f"kernel.{ext}")
    with open(src_path, "w") as f:
        f.write(src)

    cmd = ["g++", "-O3", "-fopenmp", "-shared"]
    if not is_windows:
        cmd.append("-fPIC")
    # Static-link the C/C++ runtime so the shared library doesn't depend on
    # separate libgcc/libstdc++ DLLs at load time. (-static-libgomp is
    # deliberately NOT used here -- it isn't recognized by every GCC build,
    # e.g. stock Ubuntu g++; the OpenMP runtime dependency is instead handled
    # in _load_shared_lib by pointing ctypes at the compiler's own directory,
    # which is where MinGW-w64 ships libgomp-1.dll on Windows.)
    cmd += ["-static-libgcc", "-static-libstdc++"]
    cmd += [src_path, "-o", lib_path]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"g++ failed:\n{result.stderr}")
    return lib_path


def _load_shared_lib(lib_path):
    """Load the compiled kernel, making sure Windows can find MinGW's runtime
    DLLs (libgomp-1.dll etc.) even when they aren't on PATH -- they live
    alongside g++.exe itself, so add that directory to the DLL search path."""
    if platform.system() == "Windows":
        gxx_path = shutil.which("g++")
        if gxx_path:
            compiler_dir = os.path.dirname(gxx_path)
            try:
                os.add_dll_directory(compiler_dir)
            except (AttributeError, OSError):
                pass  # Python < 3.8, or directory already added -- best effort
    return ctypes.CDLL(lib_path)


def compile_fused_cpp(root, use_cache=True):
    """Build the fused expression, generate C++ for it, compile it into a
    shared library, and load it via ctypes. Returns (lib, ordered_boundary_tensors, source)."""
    counts = count_consumers(root)
    expr, boundary_tensors = build_fused_expr(root, counts, root.id)
    ordered = sorted(boundary_tensors, key=lambda t: t.id)
    key = _expr_shape_key(expr)

    if use_cache and key in _CPP_CACHE:
        lib, src = _CPP_CACHE[key]
        return lib, ordered, src

    src, ordered = generate_cpp_source(expr, boundary_tensors)
    build_dir = tempfile.mkdtemp(prefix="nanofuse_cpp_")
    lib_path = _compile_shared_lib(src, build_dir)
    lib = _load_shared_lib(lib_path)

    float_ptr = ctypes.POINTER(ctypes.c_float)
    lib.fused_kernel.argtypes = [ctypes.c_long] + [float_ptr] * len(ordered) + [float_ptr]
    lib.fused_kernel.restype = None
    lib.set_num_threads.argtypes = [ctypes.c_int]
    lib.get_max_threads.restype = ctypes.c_int
    lib.get_num_procs.restype = ctypes.c_int

    if use_cache:
        _CPP_CACHE[key] = (lib, src)
    return lib, ordered, src


def realize_cpp(root, num_threads=None, use_cache=True):
    """Compile (or reuse a cached compiled) C++ kernel for the fused
    expression rooted at `root`, then run it on the real data."""
    lib, ordered, src = compile_fused_cpp(root, use_cache=use_cache)
    for t in ordered:
        t.realize()

    if num_threads is not None:
        lib.set_num_threads(num_threads)

    n = int(np.prod(root.shape))
    flat_args = [np.ascontiguousarray(t._data, dtype=np.float32).ravel() for t in ordered]
    out = np.empty(n, dtype=np.float32)

    float_ptr = ctypes.POINTER(ctypes.c_float)
    ptrs = [a.ctypes.data_as(float_ptr) for a in flat_args]
    out_ptr = out.ctypes.data_as(float_ptr)

    lib.fused_kernel(ctypes.c_long(n), *ptrs, out_ptr)
    result = out.reshape(root.shape)
    root._data = result
    return result


def max_threads():
    """Hardware concurrency (omp_get_num_procs) -- unlike omp_get_max_threads,
    this is NOT affected by a prior set_num_threads() call in this process, so
    it's safe to call at any point without accidentally reading back a stale
    thread count from an earlier benchmark run."""
    dummy = LazyTensor.from_numpy(np.zeros((2, 2), dtype=np.float32)).relu()
    lib, _, _ = compile_fused_cpp(dummy)
    return lib.get_num_procs()


def clear_cache():
    _CPP_CACHE.clear()
