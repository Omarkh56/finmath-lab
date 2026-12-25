import numpy as np
import pytest

from finmath import risk as K

OUTCOMES = [10, 0, -20, -50]
PROBS = [0.90, 0.06, 0.03, 0.01]


def test_discrete_var_and_es():
    assert K.var_discrete(OUTCOMES, PROBS, 0.95) == 0
    # worst 5%: loss 50 with 1%, loss 20 with 3%, loss 0 with the remaining 1%
    assert K.es_discrete(OUTCOMES, PROBS, 0.95) == pytest.approx((50 * 0.01 + 20 * 0.03 + 0) / 0.05)
    assert K.var_discrete(OUTCOMES, PROBS, 0.98) == 20
    assert K.es_discrete(OUTCOMES, PROBS, 0.98) == pytest.approx((50 * 0.01 + 20 * 0.01) / 0.02)


def test_var_can_break_diversification_but_es_does_not():
    # Two independent bonds, each defaults (loss 100) with 4%; VaR 95% of each is 0,
    # but the 2-bond portfolio's VaR is 100: VaR is not subadditive.
    single = ([0, -100], [0.96, 0.04])
    both = ([0, -100, -200], [0.96**2, 2 * 0.96 * 0.04, 0.04**2])
    assert K.var_discrete(*single) == 0
    assert K.var_discrete(*both) > 2 * K.var_discrete(*single)
    assert K.es_discrete(*both) <= 2 * K.es_discrete(*single) + 1e-12


def test_normal_var_es():
    assert K.var_normal(0, 1, 0.95) == pytest.approx(1.644854, abs=1e-6)
    assert K.es_normal(0, 1, 0.975) == pytest.approx(2.337803, abs=1e-6)
    assert K.var_normal(0.001, 0.02, 0.99) == pytest.approx(-0.001 + 0.02 * 2.326348, abs=1e-6)


def test_historical_matches_normal_on_large_sample():
    r = np.random.default_rng(7).normal(0.0005, 0.01, 400_000)
    assert K.var_historical(r, 0.99) == pytest.approx(K.var_normal(0.0005, 0.01, 0.99), rel=0.01)
    assert K.es_historical(r, 0.99) == pytest.approx(K.es_normal(0.0005, 0.01, 0.99), rel=0.01)


def test_kupiec():
    ok = K.kupiec_test(exceptions=10, observations=1000, alpha=0.99)
    assert ok.lr_stat == pytest.approx(0, abs=1e-12) and not ok.reject
    bad = K.kupiec_test(exceptions=25, observations=1000, alpha=0.99)
    assert bad.reject


def test_rolling_backtest_on_normal_data_passes():
    r = np.random.default_rng(11).normal(0, 0.01, 3000)
    _, breaches, res = K.rolling_var_backtest(r, window=500, alpha=0.99, method="normal")
    assert res.observations == 2500
    assert not res.reject
