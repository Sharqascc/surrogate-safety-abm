"""Tests for surrogate_safety_abm.analysis.extreme_value (4-way verified).

V1 = analytic (hand-computed, no library)
V2 = scipy.stats.genpareto.sf() — independent C implementation
V3 = Monte-Carlo (genpareto.rvs, count exceedances — no formula)
V4 = mutation — proven in separate audit
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import genpareto

from surrogate_safety_abm.analysis.extreme_value import (
    GPDFit,
    fit_ttc_gpd,
)


# ============================= crash_probability: shape == 0 =============================

def test_crash_probability_shape_zero_hand_calc():
    # V1: exp(-2/4) = exp(-0.5) = 0.6065306597126334
    fit = GPDFit(threshold=2.0, shape=0.0, scale=4.0, n_exceedances=100)
    assert fit.crash_probability() == pytest.approx(0.6065306597126334, abs=1e-12)


def test_crash_probability_shape_zero_vs_scipy():
    # V2: scipy sf with c=0
    fit = GPDFit(threshold=2.0, shape=0.0, scale=4.0, n_exceedances=100)
    expected = float(genpareto.sf(2.0, c=0.0, loc=0.0, scale=4.0))
    assert fit.crash_probability() == pytest.approx(expected, rel=1e-12)


def test_crash_probability_shape_zero_monte_carlo():
    # V3: sample 200k from exponential(scale=4), fraction > 2.0 → exp(-0.5)
    samples = genpareto.rvs(c=0.0, scale=4.0, size=200_000, random_state=42)
    mc = float((samples > 2.0).mean())
    fit = GPDFit(threshold=2.0, shape=0.0, scale=4.0, n_exceedances=100)
    assert fit.crash_probability() == pytest.approx(mc, abs=0.005)


# ============================= crash_probability: shape != 0 =============================

def test_crash_probability_positive_shape_hand_calc():
    # V1: shape=0.5, scale=2, threshold=1.5
    #     arg = 1 + 0.5*1.5/2 = 1.375
    #     p   = 1.375**(-1/0.5) = 1.375**(-2) = 1/1.890625 ≈ 0.52892561983...
    fit = GPDFit(threshold=1.5, shape=0.5, scale=2.0, n_exceedances=100)
    assert fit.crash_probability() == pytest.approx(1.0 / 1.890625, rel=1e-12)


def test_crash_probability_positive_shape_vs_scipy():
    # V2
    fit = GPDFit(threshold=1.5, shape=0.5, scale=2.0, n_exceedances=100)
    expected = float(genpareto.sf(1.5, c=0.5, loc=0.0, scale=2.0))
    assert fit.crash_probability() == pytest.approx(expected, rel=1e-12)


def test_crash_probability_positive_shape_monte_carlo():
    # V3
    samples = genpareto.rvs(c=0.5, scale=2.0, size=200_000, random_state=42)
    mc = float((samples > 1.5).mean())
    fit = GPDFit(threshold=1.5, shape=0.5, scale=2.0, n_exceedances=100)
    assert fit.crash_probability() == pytest.approx(mc, abs=0.005)


def test_crash_probability_negative_shape_bounded():
    # Negative shape → bounded GPD, upper support = -scale/shape = 2.5
    # threshold=1 < 2.5 → still in support; V2 scipy agrees.
    fit = GPDFit(threshold=1.0, shape=-0.5, scale=2.0, n_exceedances=100)
    expected = float(genpareto.sf(1.0, c=-0.5, loc=0.0, scale=2.0))
    assert fit.crash_probability() == pytest.approx(expected, rel=1e-12)


# ============================= crash_probability: arg <= 0 guard =============================

def test_crash_probability_arg_negative_returns_zero():
    # shape=-2, scale=1, threshold=1 → arg = 1 + (-2)*1/1 = -1 < 0 → return 0.0
    fit = GPDFit(threshold=1.0, shape=-2.0, scale=1.0, n_exceedances=100)
    assert fit.crash_probability() == 0.0
    # V2 oracle: scipy sf at y beyond upper support (=0.5) is 0.0
    assert float(genpareto.sf(1.0, c=-2.0, loc=0.0, scale=1.0)) == 0.0


def test_crash_probability_arg_zero_returns_zero():
    # shape=-1, scale=1, threshold=1 → arg = 1 + (-1)*1/1 = 0 → return 0.0
    fit = GPDFit(threshold=1.0, shape=-1.0, scale=1.0, n_exceedances=100)
    assert fit.crash_probability() == 0.0


# ============================= fit_ttc_gpd: input validation =============================

def test_fit_threshold_zero_raises():
    with pytest.raises(ValueError, match="threshold must be positive"):
        fit_ttc_gpd([1.0, 2.0, 3.0], threshold=0.0)


def test_fit_threshold_negative_raises():
    with pytest.raises(ValueError, match="threshold must be positive"):
        fit_ttc_gpd([1.0, 2.0, 3.0], threshold=-1.0)


def test_fit_too_few_exceedances():
    # 5 values all below threshold = 5 exceedances < 10
    with pytest.raises(ValueError, match=r"need at least 10 exceedances, got 5"):
        fit_ttc_gpd([1.0, 2.0, 3.0, 4.0, 5.0], threshold=10.0)


def test_fit_exactly_ten_exceedances_ok():
    # Boundary: exactly 10 exceedances must succeed (not raise).
    ttc = [float(i) for i in range(1, 11)]  # 10 values, all < threshold 100
    fit = fit_ttc_gpd(ttc, threshold=100.0)
    assert fit.n_exceedances == 10


# ============================= fit_ttc_gpd: filtering + recovery =============================

def test_fit_filters_only_below_threshold():
    # Values: 100 below, 5 above. Only 100 counted.
    rng = np.random.default_rng(7)
    below = list(rng.uniform(0.0, 5.0, size=100))    # < threshold=5? no — uniform 0..5
    below = [min(b, 4.9) for b in below]              # ensure < 5
    above = [10.0, 20.0, 30.0, 40.0, 50.0]
    fit = fit_ttc_gpd(below + above, threshold=5.0)
    assert fit.n_exceedances == len([t for t in below if t < 5.0])


def test_fit_recovers_known_gpd_parameters():
    # V1: generate GPD, transform to TTC, fit, recover crash_probability
    # V2: scipy.genpareto.fit on the same exceedances → identical params
    # V3: scipy.genpareto.sf on the fitted params → matches crash_probability()
    rng = np.random.default_rng(42)
    true_shape, true_scale, true_threshold = 0.3, 2.0, 5.0

    exceedances = genpareto.rvs(c=true_shape, scale=true_scale, size=2000,
                                random_state=rng)
    ttc_values = list(true_threshold - exceedances)   # all < threshold

    fit = fit_ttc_gpd(ttc_values, threshold=true_threshold)

    # V1: analytic on TRUE params
    true_prob = float(genpareto.sf(true_threshold, c=true_shape, scale=true_scale))
    assert fit.crash_probability() == pytest.approx(true_prob, rel=0.15)

    # V2: independent refit via genpareto.fit — should match to numerical precision
    refit = genpareto.fit(exceedances, floc=0.0)
    assert fit.shape == pytest.approx(refit[0], rel=1e-6)
    assert fit.scale == pytest.approx(refit[2], rel=1e-6)

    # V3: crash_probability() vs genpareto.sf on RECOVERED params
    expected_from_recovered = float(genpareto.sf(true_threshold, c=fit.shape, scale=fit.scale))
    assert fit.crash_probability() == pytest.approx(expected_from_recovered, rel=1e-10)


def test_fit_field_types():
    rng = np.random.default_rng(11)
    exceed = genpareto.rvs(c=0.2, scale=1.5, size=50, random_state=rng)
    ttc = list(3.0 - exceed)
    fit = fit_ttc_gpd(ttc, threshold=3.0)
    assert isinstance(fit.shape, float)
    assert isinstance(fit.scale, float)
    assert isinstance(fit.threshold, float)
    assert fit.threshold == 3.0
    assert isinstance(fit.n_exceedances, int)
