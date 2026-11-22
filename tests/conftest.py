import shutil

import numpy as np
import pytest

from nanofuse import codegen
from nanofuse.core import LazyTensor

HAS_GXX = shutil.which("g++") is not None
requires_gxx = pytest.mark.skipif(not HAS_GXX, reason="g++ not found on PATH")


@pytest.fixture(autouse=True, scope="session")
def _isolated_cpp_cache(tmp_path_factory):
    """Compile C++ kernels into a throwaway directory, not ~/.cache."""
    mp = pytest.MonkeyPatch()
    mp.setenv("NANOFUSE_CACHE_DIR", str(tmp_path_factory.mktemp("nanofuse_cache")))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _fresh_kernel_caches():
    """Each test starts with empty in-process kernel caches, so a test cannot
    pass or fail because of what an earlier test compiled."""
    codegen.clear_cache()
    if HAS_GXX:
        from nanofuse import cpp_codegen
        cpp_codegen.clear_cache()
    yield


def arr(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def leaf(a):
    return LazyTensor.from_numpy(a)
