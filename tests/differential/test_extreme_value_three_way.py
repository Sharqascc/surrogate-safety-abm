"""Three-way validation for extreme_value.fit_ttc_gpd.

WHAT THIS CAN AND CANNOT DETECT
-------------------------------
The implementation's body is::

    exceedances = [threshold - t for t in ttc_values if t < threshold]
    shape, _, scale = genpareto.fit(exceedances, floc=0.0)

Leg 3 below makes *the same call*. It can therefore detect a *wiring* bug —
threshold-t vs t-threshold, dropped or changed floc, wrong tail filter — but it
CANNOT detect a GPD-MLE numerical bug, because it would reproduce it.

Leg 2 is the only leg that can catch a numerical problem: an independent
optimiser (Nelder-Mead on the analytic GPD negative log-likelihood, seeded from
method-of-moments) that shares no code with scipy.stats.genpareto.fit.

  leg 1 = extreme_value.fit_ttc_gpd
  leg 2 = independent MLE on analytic GPD NLL
  leg 3 = scipy.stats.genpareto.fit(exceedances, floc=0.0)  [wiring only]

DO NOT LOOSEN rtol if this fails. The failure diagnostic reports whether
leg 2 converged; a genuine disagreement means one optimiser is at a different
optimum, or one has a support/sign error.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize
from scipy.stats import genpareto as scipy_genpareto

from surrogate_safety_abm.analysis import extreme_value
from tests._three_way import assert_three_way_agree


def _manual_gpd_mle(exceedances):
    """MLE by multi-start NLL minimisation.

    A single start from method-of-moments was found during initial validation
    to land in a worse local optimum (NLL = -25.1475 vs true MLE -25.1790).
    Multi-start with a grid over (xi, beta/m) was verified to reach the global
    optimum on that same seed.
    """
    y = np.asarray(exceedances, dtype=float)
    n = y.size
    m = float(y.mean())
    v = float(y.var(ddof=1))
    xi_mom = 0.5 * (1.0 - m * m / v)
    beta_mom = m * (1.0 - xi_mom)

    def nll(params):
        xi, log_beta = params
        beta = math.exp(log_beta)
        if abs(xi) < 1e-9:
            return float(n * math.log(beta) + y.sum() / beta)
        arg = 1.0 + xi * y / beta
        if np.any(arg <= 0.0):
            return 1e300
        return float(n * math.log(beta) + (1.0 + 1.0 / xi) * np.sum(np.log(arg)))

    starts = [(xi_mom, math.log(max(beta_mom, 1e-9)))]
    for xi_s in (-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4):
        for ratio in (0.5, 1.0, 2.0):
            starts.append((xi_s, math.log(max(m * ratio, 1e-9))))

    best = None
    for x0 in starts:
        res = optimize.minimize(
            nll, x0=np.array(x0), method="Nelder-Mead",
            options={"xatol": 1e-12, "fatol": 1e-14,
                     "maxiter": 20000, "adaptive": True},
        )
        if best is None or res.fun < best.fun:
            best = res

    if best is None or not best.success:
        pytest.fail(f"leg 2 (independent MLE) did not converge from any of "
                    f"{len(starts)} starts: {getattr(best, 'message', 'none')}")
    return float(best.x[0]), float(math.exp(best.x[1]))


@pytest.fixture
def ttc_sample():
    rng = np.random.default_rng(20240609)
    bulk = rng.uniform(1.0, 6.0, size=400)
    tail = 1.0 - rng.exponential(0.35, size=90)
    return np.concatenate([bulk, tail]).tolist()


def test_fit_ttc_gpd_agrees_with_manual_mle(ttc_sample):
    threshold = 1.0
    fit = extreme_value.fit_ttc_gpd(ttc_sample, threshold)
    exceedances = [threshold - t for t in ttc_sample if t < threshold]

    leg1 = np.array([fit.shape, fit.scale, fit.n_exceedances], dtype=float)

    xi2, beta2 = _manual_gpd_mle(exceedances)
    leg2 = np.array([xi2, beta2, len(exceedances)], dtype=float)

    shape3, _loc3, scale3 = scipy_genpareto.fit(exceedances, floc=0.0)
    leg3 = np.array([shape3, scale3, len(exceedances)], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=5e-3, atol=1e-5,
        labels=("fit_ttc_gpd", "manual_mle_multistart", "scipy_genpareto [wiring]"))


def test_fit_ttc_gpd_rejects_short_tail():
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd([0.5] * 5, 1.0)


def test_fit_ttc_gpd_rejects_empty():
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd([], 1.0)


def test_fit_ttc_gpd_rejects_single():
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd([0.5], 1.0)


def test_fit_ttc_gpd_rejects_bad_threshold():
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd([0.5] * 20, 0.0)


# ── EDGE-CASE ASSERTIONS (not protocol three-way; one-way literal asserts) ──
# These close specific bug classes (<= vs <, off-by-one in count, empty tail).
# They are NOT on the three-way manifest and add no protocol credit — the
# three-way status of fit_ttc_gpd is unchanged (baseline, two-way only).

def test_fit_ttc_gpd_boundary_at_threshold():
    """Value exactly equal to threshold is NOT an exceedance (spec: t < threshold).

    Fixture: 2 values AT threshold + 10 strictly below.
    If impl uses <=, count is 12. If impl uses <, count is 10.
    Varied exceedance values (0.1-0.9) so genpareto.fit has real variance.
    """
    ttc = [1.0, 1.0, 0.5, 0.4, 0.3, 0.6, 0.7, 0.2, 0.8, 0.1, 0.9, 0.35]
    fit = extreme_value.fit_ttc_gpd(ttc, threshold=1.0)
    assert fit.n_exceedances == 10, (
        f"expected 10 (strict t < threshold), got {fit.n_exceedances}. "
        f"12 means impl uses <= ; 11 means it drops only one of the two equal values"
    )


def test_fit_ttc_gpd_verified_exceedance_count():
    """Hand-built: 15 distinct values below, 5 above → 15 exceedances."""
    ttc = [0.5 + 0.01 * i for i in range(15)] + [2.0, 2.5, 3.0, 3.5, 4.0]
    fit = extreme_value.fit_ttc_gpd(ttc, threshold=1.0)
    assert fit.n_exceedances == 15


def test_fit_ttc_gpd_ten_exceedances_boundary():
    """Spec requires >= 10 exceedances. 9 raises, 10 works."""
    nine = [0.5, 0.4, 0.3, 0.6, 0.7, 0.2, 0.8, 0.1, 0.9]
    ten = nine + [0.35]
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd(nine, threshold=1.0)
    fit = extreme_value.fit_ttc_gpd(ten, threshold=1.0)
    assert fit.n_exceedances == 10


def test_fit_ttc_gpd_no_exceedances_raises():
    """All values at or above threshold → 0 exceedances → ValueError."""
    ttc = [2.0, 2.5, 3.0] * 5
    with pytest.raises(ValueError):
        extreme_value.fit_ttc_gpd(ttc, threshold=1.0)


def test_fit_ttc_gpd_duplicates_counted():
    """Repeated values are distinct exceedances, not deduplicated."""
    ttc = [0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.3, 0.3, 0.3,
           0.6, 0.6, 0.6, 0.7, 0.7, 0.7]
    fit = extreme_value.fit_ttc_gpd(ttc, threshold=1.0)
    assert fit.n_exceedances == 15


def test_fit_ttc_gpd_documents_nan_inf_silent_skip():
    """FINDING — current (undocumented) behaviour, not a claim of correctness.

    NaN and +inf satisfy ``t < threshold == False`` and are silently excluded.
    -inf satisfies ``t < threshold == True`` and produces exceedance = +inf,
    which crashes scipy.stats.genpareto.fit with a numerical error.

    A future fix should add:
        if any(not math.isfinite(t) for t in ttc_values):
            raise ValueError("TTC values must be finite")

    This test asserts today's behaviour so a future change is a visible diff.
    """
    import math
    ttc = [math.nan, math.inf] + [0.5 + 0.01*i for i in range(10)]
    fit = extreme_value.fit_ttc_gpd(ttc, threshold=1.0)
    assert fit.n_exceedances == 10, (
        "expected NaN and +inf excluded; if this changes, someone added "
        "explicit non-finite validation — update the finding"
    )
