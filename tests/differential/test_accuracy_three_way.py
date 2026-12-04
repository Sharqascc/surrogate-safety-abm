"""Three-way validation for accuracy.mean_diff_ci95."""
from __future__ import annotations

import numpy as np
import pytest
import statsmodels.stats.weightstats as ws
from scipy import stats

from surrogate_safety_abm.analysis.accuracy import mean_diff_ci95
from tests._three_way import assert_three_way_agree


def _three(obs, sim):
    leg1 = mean_diff_ci95(obs, sim)
    ci2  = stats.ttest_ind(sim, obs, equal_var=False).confidence_interval(0.95)
    leg2 = (float(np.mean(sim) - np.mean(obs)), ci2.low, ci2.high)
    cm   = ws.CompareMeans.from_data(sim, obs)
    lo, hi = cm.tconfint_diff(alpha=0.05, usevar="unequal")
    leg3 = (float(np.mean(sim) - np.mean(obs)), lo, hi)
    return leg1, leg2, leg3


@pytest.mark.three_way
@pytest.mark.parametrize("n,seed", [(30, 0), (100, 1), (500, 2)])
def test_mean_diff_ci95_three_way(n, seed):
    rng = np.random.default_rng(seed)
    obs = rng.normal(2.0, 0.5, n).tolist()
    sim = rng.normal(2.1, 0.6, n).tolist()
    assert_three_way_agree(
        *_three(obs, sim),
        rtol=1e-6, atol=1e-9,
        labels=("analytic_welch", "scipy_ttest",
                "statsmodels_comparemeans (answer key)"),
    )
