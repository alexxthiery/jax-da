"""Shared test setup."""
import os

import jax
import pytest

# CPU unless JAX_PLATFORMS says otherwise: parallel workers on one GPU would each preallocate most of
# its memory, and the float64 reference comparisons are small.
if not os.environ.get("JAX_PLATFORMS"):
    jax.config.update("jax_platforms", "cpu")

# Reference comparisons (SciPy, NumPy, the Kalman oracle) need float64.
jax.config.update("jax_enable_x64", True)

# Setting JAX_COMPILATION_CACHE_DIR reuses compilations across runs. The suite compiles many small
# programs, below JAX's default 1 s threshold for caching, so cache all of them.
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config):
    """Workers for ``-n auto``: the CPUs this process may use, at most 8.

    On Linux this is the batch job's allocation, where xdist would count the whole node. The suite
    runs no faster on more than 8, and each worker is a full JAX process. ``-n N`` and
    PYTEST_XDIST_AUTO_NUM_WORKERS override it.
    """
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None  # xdist reads it
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return min(cpus or 1, 8)
