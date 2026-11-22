"""Second codegen target: emit C++ with an OpenMP-parallelized loop for each
fused group, compile it into a shared library with g++, and call it via ctypes.
Same partitioning and canonical keys as the Python target -- only the code
emitted for a key differs.

Why C++ at all: the generated loop computes every output element in a single
pass, reading each input once and writing the output once, with no temporary
arrays -- the memory-level fusion the NumPy-based paths cannot do. And NumPy
runs elementwise ops on one core; `#pragma omp parallel for` spreads the loop
across cores. (MATMUL groups still go to NumPy, whose BLAS may itself be
multi-threaded.)

ctypes (not pybind11) is a deliberate choice: the compiled library exports a
plain C function (extern "C") and never links against the Python C API, so
it does not need to match CPython's ABI -- which matters when compiling with
MinGW-w64 against an MSVC-built Python on Windows.

Safety at the Python/C boundary: ctypes cannot check what the C side does
with a pointer, so `_run_group` verifies the argument count, dtype,
contiguity and element count of every array before calling the kernel.

Compiled libraries are cached on disk, named by a hash of their source, in
$NANOFUSE_CACHE_DIR, else $XDG_CACHE_HOME/nanofuse, else ~/.cache/nanofuse
(on every OS). The cache size is bounded by the number of distinct kernels,
and later runs skip the g++ step entirely.
"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import numpy as np

from .fusion import execute_groups

_CPP_CACHE = {}
_CXXFLAGS = ["-O3", "-fopenmp", "-shared", "-static-libgcc", "-static-libstdc++"]


def _emit_cpp(key, idx="i"):
    tag = key[0]
    if tag == 'leaf':
        return f"v{key[1]}[{idx}]"
    if tag == 'add':
        return f"({_emit_cpp(key[1], idx)} + {_emit_cpp(key[2], idx)})"
    if tag == 'mul':
        return f"({_emit_cpp(key[1], idx)} * {_emit_cpp(key[2], idx)})"
    if tag == 'relu':
        return f"std::max({_emit_cpp(key[1], idx)}, 0.0f)"
    raise ValueError(f"unknown expr tag {tag}")


def _n_args(key):
    if key[0] == 'leaf':
        return key[1] + 1
    return max(_n_args(k) for k in key[1:])


def generate_cpp_source(key):
    params = ", ".join(f"const float* v{i}" for i in range(_n_args(key)))
    return f'''#include <omp.h>
#include <algorithm>
#include <cstdint>

extern "C" {{

void fused_kernel(int64_t n, {params}, float* out) {{
    #pragma omp parallel for
    for (int64_t i = 0; i < n; i++) {{
        out[i] = {_emit_cpp(key)};
    }}
}}

void set_num_threads(int n) {{
    omp_set_num_threads(n);
}}

int get_num_procs() {{
    return omp_get_num_procs();
}}

}}
'''


def _cache_dir():
    # Deliberately not %LOCALAPPDATA% on Windows: the Microsoft Store build of
    # Python silently redirects its own writes under AppData to a private
    # folder, so g++ (a separate process) could not see the source file.
    d = os.environ.get("NANOFUSE_CACHE_DIR")
    if not d:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "nanofuse")
    os.makedirs(d, exist_ok=True)
    return d


def _compile_shared_lib(src):
    """Compile `src` into the on-disk cache (or reuse an earlier build) and
    return the library path. Raises FileNotFoundError if g++ is missing and
    RuntimeError if compilation fails."""
    is_windows = platform.system() == "Windows"
    flags = _CXXFLAGS + ([] if is_windows else ["-fPIC"])
    digest = hashlib.sha256((src + " ".join(flags)).encode()).hexdigest()[:16]
    cache = _cache_dir()
    lib_path = os.path.join(cache, f"kernel_{digest}.{'dll' if is_windows else 'so'}")
    if os.path.exists(lib_path):
        return lib_path

    # Build in a private temp dir, then atomically move the result into place,
    # so a concurrent process never loads a half-written library.
    with tempfile.TemporaryDirectory(prefix="build_", dir=cache) as build_dir:
        src_path = os.path.join(build_dir, "kernel.cpp")
        tmp_lib = os.path.join(build_dir, os.path.basename(lib_path))
        with open(src_path, "w") as f:
            f.write(src)
        result = subprocess.run(["g++", *flags, src_path, "-o", tmp_lib],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"g++ failed:\n{result.stderr}")
        try:
            os.replace(tmp_lib, lib_path)
        except OSError:
            if not os.path.exists(lib_path):   # lost a race with another process: fine
                raise
    return lib_path


def _load_shared_lib(lib_path):
    """Load the compiled kernel. On Windows, MinGW's runtime DLLs (libgomp-1.dll)
    live next to g++.exe, so add that directory to the DLL search path."""
    if platform.system() == "Windows":
        gxx_path = shutil.which("g++")
        if gxx_path:
            try:
                os.add_dll_directory(os.path.dirname(gxx_path))
            except (AttributeError, OSError):
                pass
    return ctypes.CDLL(lib_path)


def get_cpp_kernel(key, use_cache=True):
    """Return (lib, src) for a canonical key."""
    if use_cache and key in _CPP_CACHE:
        return _CPP_CACHE[key]
    src = generate_cpp_source(key)
    lib = _load_shared_lib(_compile_shared_lib(src))
    float_ptr = ctypes.POINTER(ctypes.c_float)
    lib.fused_kernel.argtypes = [ctypes.c_int64] + [float_ptr] * _n_args(key) + [float_ptr]
    lib.fused_kernel.restype = None
    lib.set_num_threads.argtypes = [ctypes.c_int]
    lib.get_num_procs.restype = ctypes.c_int
    entry = (lib, src)
    if use_cache:
        _CPP_CACHE[key] = entry
    return entry


def _run_group(group, num_threads=None, use_cache=True):
    lib, _ = get_cpp_kernel(group.key, use_cache)
    n = int(np.prod(group.root.shape))
    args = [np.ascontiguousarray(t._data, dtype=np.float32).ravel() for t in group.leaves]

    # Validate everything the C side will trust blindly.
    n_params = len(lib.fused_kernel.argtypes) - 2
    if len(args) != n_params:
        raise RuntimeError(f"kernel expects {n_params} inputs, got {len(args)}")
    for t, a in zip(group.leaves, args):
        if a.size != n or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"input {t!r} has {a.size} float32 elements, kernel needs {n}")

    if num_threads is not None:
        lib.set_num_threads(num_threads)
    out = np.empty(n, dtype=np.float32)
    float_ptr = ctypes.POINTER(ctypes.c_float)
    lib.fused_kernel(ctypes.c_int64(n), *[a.ctypes.data_as(float_ptr) for a in args],
                     out.ctypes.data_as(float_ptr))
    return out.reshape(group.root.shape)


def realize_cpp(root, num_threads=None, use_cache=True):
    """Run every fused group of the graph as a compiled C++ kernel (MATMUL via NumPy)."""
    return execute_groups(root, lambda g: _run_group(g, num_threads, use_cache))


def max_threads():
    """Number of processors OpenMP sees (omp_get_num_procs). Unlike
    omp_get_max_threads it is not changed by an earlier set_num_threads()."""
    lib, _ = get_cpp_kernel(('relu', ('leaf', 0)))
    return lib.get_num_procs()


def clear_cache():
    """Forget the in-process kernels (libraries on disk are kept and reused)."""
    _CPP_CACHE.clear()
