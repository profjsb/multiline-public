"""Test-session settings.

Tests run in parallel (pytest-xdist, ``-n auto`` in pytest.ini). Each worker
is its own process, so BLAS/OpenMP thread pools are pinned to one thread to
stop the workers oversubscribing the CPU (with 16 workers and default thread
pools the suite runs 3x slower than serial). Set before NumPy is imported;
an explicit value in the environment wins.
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")
