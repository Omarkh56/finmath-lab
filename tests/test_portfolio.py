import numpy as np
import pytest

from finmath import portfolio as P

MU = np.array([0.08, 0.12, 0.15])
VOL = np.array([0.15, 0.20, 0.30])
CORR = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.5], [0.2, 0.5, 1.0]])
COV = np.outer(VOL, VOL) * CORR
RF = 0.03


def test_geometric_below_arithmetic():
    r = [0.5, -0.5]
    assert P.arithmetic_mean(r) == 0
    assert P.geometric_mean(r) == pytest.approx(np.sqrt(0.75) - 1)


def test_two_asset_gmv_formula_matches_matrix_version():
    s1, s2, rho = 0.2, 0.3, 0.25
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    assert P.two_asset_gmv_weight(s1, s2, rho) == pytest.approx(P.gmv_weights(cov)[0])


def test_gmv_beats_random_portfolios():
    w = P.gmv_weights(COV)
    best = P.portfolio_vol(w, COV)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        x = rng.normal(size=3)
        x /= x.sum()
        assert P.portfolio_vol(x, COV) >= best - 1e-12


def test_tangency_has_highest_sharpe():
    w = P.tangency_weights(MU, COV, RF)
    best = P.sharpe_ratio(P.portfolio_return(w, MU), P.portfolio_vol(w, COV), RF)
    rng = np.random.default_rng(2)
    for _ in range(2000):
        x = rng.normal(size=3)
        x /= x.sum()
        s = P.sharpe_ratio(P.portfolio_return(x, MU), P.portfolio_vol(x, COV), RF)
        assert s <= best + 1e-12


def test_tangency_refused_when_rf_above_gmv_return():
    with pytest.raises(ValueError):
        P.tangency_weights(MU, COV, rf=P.gmv_return(MU, COV) + 0.001)


def test_tangency_lies_on_frontier():
    w = P.tangency_weights(MU, COV, RF)
    r = P.portfolio_return(w, MU)
    assert P.portfolio_vol(w, COV) == pytest.approx(P.portfolio_vol(P.min_variance_weights(MU, COV, r), COV))
    assert r > P.gmv_return(MU, COV)


def test_frontier_hits_target_and_matches_closed_form():
    target = 0.11
    w = P.min_variance_weights(MU, COV, target)
    assert w.sum() == pytest.approx(1)
    assert P.portfolio_return(w, MU) == pytest.approx(target)
    rets, vols = P.efficient_frontier(MU, COV, n_points=50, max_return=0.2)
    i = np.argmin(abs(rets - target))
    w_i = P.min_variance_weights(MU, COV, rets[i])
    assert vols[i] == pytest.approx(P.portfolio_vol(w_i, COV))


def test_frontier_starts_at_gmv():
    rets, vols = P.efficient_frontier(MU, COV)
    w = P.gmv_weights(COV)
    assert rets[0] == pytest.approx(P.portfolio_return(w, MU))
    assert vols[0] == pytest.approx(P.portfolio_vol(w, COV))


def test_cal_weights():
    assert P.cal_weight_for_risk_aversion(0.11, 0.2, 0.03, 4) == pytest.approx(0.5)
    assert P.cal_weight_for_target_vol(0.1, 0.25) == pytest.approx(0.4)


def test_regression_beta_equals_cov_over_var():
    rng = np.random.default_rng(3)
    m = rng.normal(0.005, 0.04, 500)
    a = 0.001 + 1.3 * m + rng.normal(0, 0.02, 500)
    res = P.single_index_regression(a, m)
    assert res.beta == pytest.approx(np.cov(a, m)[0, 1] / np.var(m, ddof=1))
    assert 1.1 < res.beta < 1.5
    assert 0 < res.r_squared < 1


def test_performance_measures():
    assert P.capm_expected_return(0.03, 1.2, 0.08) == pytest.approx(0.09)
    assert P.jensens_alpha(0.1, 1.2, 0.03, 0.08) == pytest.approx(0.01)
    assert P.treynor_ratio(0.1, 1.4, 0.03) == pytest.approx(0.05)
    assert P.information_ratio(0.02, 0.08) == pytest.approx(0.25)
