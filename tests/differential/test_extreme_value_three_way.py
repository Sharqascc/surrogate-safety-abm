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
