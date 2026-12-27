import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import gaussian_kde

from pythresh.thresholds.thresh_utility import gen_cdf

SCORES = np.array([0.0, 0.05, 0.12, 0.2, 0.25, 0.35, 0.8, 1.0])


def _integrated_cdf(data, grid):
    kde = gaussian_kde(data)
    return np.array([kde.integrate_box_1d(-np.inf, point) for point in grid])


@pytest.mark.parametrize(
    "data",
    [SCORES, SCORES * 20, SCORES * 0.05, SCORES + 7, SCORES * 1e-8 + 1, np.array([-1.0, 0.0, 1.0])],
    ids=["normalized", "scaled-up", "scaled-down", "translated", "near-constant", "unit-variance"],
)
def test_gen_cdf_matches_kde_integral(data):
    actual, grid = gen_cdf(data, data.min(), data.max(), 17)

    assert_allclose(actual, _integrated_cdf(data, grid), rtol=1e-12, atol=1e-12)


def test_gen_cdf_interpolation_matches_kde_integral():
    actual, grid = gen_cdf(SCORES, 0, 1, 5001)

    assert_allclose(actual, _integrated_cdf(SCORES, grid), rtol=1e-10, atol=1e-12)


def test_cpd_cdf_uses_integrated_kde():
    rpt = pytest.importorskip("ruptures")
    from pythresh.thresholds.cpd import CPD

    scores = np.linspace(0, 1, 40) ** 2
    grid = np.linspace(0, 1, len(scores) * 3)
    cdf = _integrated_cdf(scores, grid)
    change = rpt.Dynp().fit(cdf).predict(n_bkps=1)
    expected_threshold = grid[change[0]]
    expected_labels = (scores >= expected_threshold).astype(int)

    model = CPD().fit(scores)

    assert model.thresh_ == pytest.approx(expected_threshold)
    assert_array_equal(model.labels_, expected_labels)
    assert_array_equal(model.predict(scores), expected_labels)
