"""Helper enforcing the three-way validation protocol."""
from __future__ import annotations
import numpy as np


def assert_three_way_agree(leg1, leg2, leg3, *, rtol=1e-6, atol=1e-9, labels=None):
    """Assert three independent computations agree.

    ``leg3`` is the answer key (scipy.stats, statistics, statsmodels, sklearn,
    lmoments3, mpmath). ``leg1`` and ``leg2`` must agree with it.
    """
    labels = labels or ("leg1", "leg2", "leg3 (answer key)")
    a   = np.atleast_1d(np.asarray(leg1, dtype=float))
    b   = np.atleast_1d(np.asarray(leg2, dtype=float))
    key = np.atleast_1d(np.asarray(leg3, dtype=float))
    for leg, name in ((a, labels[0]), (b, labels[1])):
        if leg.shape != key.shape:
            raise AssertionError(f"{name}: shape {leg.shape} vs key {key.shape}")
        if not np.allclose(leg, key, rtol=rtol, atol=atol, equal_nan=False):
            diff = float(np.nanmax(np.abs(leg - key)))
            raise AssertionError(
                f"{name} disagrees with {labels[2]} by {diff:.3e} "
                f"(rtol={rtol}, atol={atol}). BUG — rewrite the code."
            )
