"""Shared bits for the bench_*.py scripts."""
import os
import platform

import numpy as np


def describe_machine():
    return (f"{platform.system()} {platform.release()} | {platform.machine()} | "
            f"{os.cpu_count()} logical CPUs | Python {platform.python_version()} | NumPy {np.__version__}")
