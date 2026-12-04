"""Three-way validation for accuracy.compare (the Table-2 aggregator).

WHAT THIS CAN AND CANNOT DETECT
-------------------------------
compare() is a *composition*: it calls mean_diff_ci95, ks_test,
wasserstein_distance, rmse, mae, pearson_r and packs the results into
AccuracyReport. The realistic failure mode is mis-wiring (wrong metric in a
field, paired metrics computed on mismatched lengths), not a numeric bug
inside the metrics themselves.

  leg 1 = accuracy.compare(...)          implementation under test
  leg 2 = re-composed report             calls each public metric separately,
                                         then packs. Independent of compare's
                                         body, NOT independent of the metric
                                         implementations.
  leg 3 = direct canonical answer key    sklearn.metrics (rmse, mae),
                                         scipy.stats (pearsonr, ks_2samp,
                                         wasserstein_distance, ttest_ind for
                                         the Welch df), statistics.fmean.

If compare mis-wires a field, leg 1 disagrees with legs 2 and 3. If a *metric*
is wrong, all three legs agree on the wrong value — that bug belongs to the
metric's own test, not to this one.

KNOWN RISK (read before debugging a failure): mean_diff_ci95's body was not
available when this test was written. The expected direction here is
mean_diff = mean(simulated) - mean(observed). A sign-flipped failure at
indices 11-13 means the implementation uses the opposite convention.
"""
from __future__ import annotations

import math
import statistics

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

from surrogate_safety_abm.analysis import accuracy
from tests._three_way import assert_three_way_agree

FIELDS = (
    "n_observed", "n_simulated", "rmse", "mae", "pearson_r", "pearson_p",
    "ks_statistic", "ks_p", "wasserstein", "mean_observed", "mean_simulated",
    "mean_diff", "mean_diff_ci95_low", "mean_diff_ci95_high",
)


def _vector(report):
    return np.array([getattr(report, f) for f in FIELDS], dtype=float)


def _welch_ci(obs, sim):
    """Welch CI via scipy's own ttest_ind df — not the impl's closed form."""
    n1, n2 = len(obs), len(sim)
    m1, m2 = statistics.fmean(obs), statistics.fmean(sim)
    v1, v2 = statistics.variance(obs), statistics.variance(sim)
    se = math.sqrt(v1 / n1 + v2 / n2)
    df = float(stats.ttest_ind(obs, sim, equal_var=False).df)
    t_crit = float(stats.t.ppf(0.975, df))
    diff = m2 - m1
    return diff, diff - t_crit * se, diff + t_crit * se


@pytest.fixture
def paired():
    rng = np.random.default_rng(20240607)
    n = 150
    return (rng.normal(10.0, 2.0, size=n).tolist(),
            rng.normal(10.4, 2.3, size=n).tolist())


@pytest.mark.three_way
def test_compare_three_way_paired(paired):
    o, s = paired
    leg1 = _vector(accuracy.compare(o, s))

    r2, rp2 = accuracy.pearson_r(o, s)
    ks2, kp2 = accuracy.ks_test(o, s)
    d2, lo2, hi2 = accuracy.mean_diff_ci95(o, s)
    leg2 = np.array([
        len(o), len(s), accuracy.rmse(o, s), accuracy.mae(o, s),
        r2, rp2, ks2, kp2, accuracy.wasserstein_distance(o, s),
        statistics.fmean(o), statistics.fmean(s), d2, lo2, hi2,
    ], dtype=float)

    r3, p3 = stats.pearsonr(o, s)
    ks3, kp3 = stats.ks_2samp(o, s)
    d3, lo3, hi3 = _welch_ci(o, s)
    leg3 = np.array([
        len(o), len(s),
        math.sqrt(mean_squared_error(o, s)), mean_absolute_error(o, s),
        float(r3), float(p3), float(ks3), float(kp3),
        float(stats.wasserstein_distance(o, s)),
        statistics.fmean(o), statistics.fmean(s), d3, lo3, hi3,
    ], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
        labels=("compare", "recomposed", "sklearn+scipy+statistics"))


@pytest.mark.three_way
def test_compare_three_way_unpaired():
    rng = np.random.default_rng(20240608)
    o = rng.normal(10.0, 2.0, size=120).tolist()
    s = rng.normal(10.5, 2.5, size=90).tolist()
    rep = accuracy.compare(o, s)

    for f in ("rmse", "mae", "pearson_r", "pearson_p"):
        assert math.isnan(getattr(rep, f)), f"{f} must be NaN when unpaired"

    leg1 = np.array([rep.n_observed, rep.n_simulated, rep.ks_statistic, rep.ks_p,
                     rep.wasserstein, rep.mean_observed, rep.mean_simulated,
                     rep.mean_diff, rep.mean_diff_ci95_low, rep.mean_diff_ci95_high],
                    dtype=float)

    ks2, kp2 = accuracy.ks_test(o, s)
    d2, lo2, hi2 = accuracy.mean_diff_ci95(o, s)
    leg2 = np.array([len(o), len(s), ks2, kp2, accuracy.wasserstein_distance(o, s),
                     statistics.fmean(o), statistics.fmean(s), d2, lo2, hi2], dtype=float)

    ks3, kp3 = stats.ks_2samp(o, s)
    d3, lo3, hi3 = _welch_ci(o, s)
    leg3 = np.array([len(o), len(s), float(ks3), float(kp3),
                     float(stats.wasserstein_distance(o, s)),
                     statistics.fmean(o), statistics.fmean(s), d3, lo3, hi3], dtype=float)

    assert_three_way_agree(leg1, leg2, leg3, rtol=1e-9, atol=1e-12,
        labels=("compare_unpaired", "recomposed_unpaired", "scipy+statistics"))


def test_compare_empty_rejected():
    """_check_inputs should refuse empty input. If this fails, that's a real gap."""
    with pytest.raises((ValueError, IndexError)):
        accuracy.compare([], [])
