"""Three-way validation for remaining accuracy.py metrics.

leg1 = accuracy.<fn>          (implementation under test)
leg2 = pure-Python / numpy    (independent reimplementation)
leg3 = canonical library      (sklearn / scipy — the answer key)
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import ks_2samp          as scipy_ks_2samp
from scipy.stats import pearsonr          as scipy_pearsonr
from scipy.stats import wasserstein_distance as scipy_wasserstein

from surrogate_safety_abm.analysis import accuracy
from tests._three_way import assert_three_way_agree


@pytest.fixture
def pair():
    rng = np.random.default_rng(20240501)
    n = 200
    return (rng.normal(10.0, 2.0, size=n).tolist(),
            rng.normal(10.4, 2.3, size=n).tolist())


@pytest.mark.three_way
def test_rmse_three_way(pair):
    o, s = pair
    leg1 = accuracy.rmse(o, s)
    leg2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(o, s)) / len(o))
    from sklearn.metrics import mean_squared_error
    leg3 = math.sqrt(mean_squared_error(o, s))
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-10, atol=1e-12,
        labels=("accuracy_rmse", "pure_python", "sklearn (answer key)"))


@pytest.mark.three_way
def test_mae_three_way(pair):
    o, s = pair
    leg1 = accuracy.mae(o, s)
    leg2 = sum(abs(a - b) for a, b in zip(o, s)) / len(o)
    from sklearn.metrics import mean_absolute_error
    leg3 = mean_absolute_error(o, s)
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-10, atol=1e-12,
        labels=("accuracy_mae", "pure_python", "sklearn (answer key)"))


@pytest.mark.three_way
def test_pearson_r_three_way(pair):
    o, s = pair
    r1, p1 = accuracy.pearson_r(o, s)
    n = len(o)
    mo = sum(o) / n
    ms = sum(s) / n
    cov = sum((a - mo) * (b - ms) for a, b in zip(o, s))
    vo = sum((a - mo) ** 2 for a in o)
    vs = sum((b - ms) ** 2 for b in s)
    leg2 = cov / math.sqrt(vo * vs)
    r3, p3 = scipy_pearsonr(o, s)
    assert_three_way_agree(r1, leg2, float(r3), rtol=1e-10, atol=1e-12,
        labels=("accuracy_pearson_r", "manual_formula",
                "scipy_pearsonr (answer key)"))
    assert p1 == pytest.approx(float(p3), rel=1e-8)


@pytest.mark.three_way
def test_ks_test_three_way(pair):
    o, s = pair
    d1, p1 = accuracy.ks_test(o, s)
    o_sorted = np.sort(o); s_sorted = np.sort(s)
    grid = np.unique(np.concatenate([o_sorted, s_sorted]))
    cdf_o = np.searchsorted(o_sorted, grid, side="right") / len(o_sorted)
    cdf_s = np.searchsorted(s_sorted, grid, side="right") / len(s_sorted)
    leg2 = float(np.max(np.abs(cdf_o - cdf_s)))
    d3, p3 = scipy_ks_2samp(o, s)
    assert_three_way_agree(d1, leg2, float(d3), rtol=1e-10, atol=1e-12,
        labels=("accuracy_ks_test", "manual_ecdf",
                "scipy_ks_2samp (answer key)"))
    assert p1 == pytest.approx(float(p3), rel=1e-8)


@pytest.mark.three_way
def test_wasserstein_distance_three_way(pair):
    o, s = pair
    leg1 = accuracy.wasserstein_distance(o, s)
    o_sorted = np.sort(o); s_sorted = np.sort(s)
    leg2 = float(np.sum(np.abs(o_sorted - s_sorted)) / len(o_sorted))
    leg3 = float(scipy_wasserstein(o, s))
    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-10, atol=1e-12,
        labels=("accuracy_wasserstein_distance", "sort_accumulate",
                "scipy_wasserstein (answer key)"))
