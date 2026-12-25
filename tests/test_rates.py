import math

import pytest

from finmath import rates as R


def test_ear_round_trip():
    for m in (1, 2, 4, 12, 365, R.CONTINUOUS):
        ear = R.effective_annual_rate(0.06, m)
        assert R.nominal_from_ear(ear, m) == pytest.approx(0.06, abs=1e-12)


def test_monthly_compounding_ear():
    # 12% compounded monthly -> 12.6825% effective
    assert R.effective_annual_rate(0.12, 12) == pytest.approx(0.126825, abs=1e-6)


def test_continuous_equals_limit_of_frequent_compounding():
    assert R.effective_annual_rate(0.05, 1_000_000) == pytest.approx(math.exp(0.05) - 1, abs=1e-7)


def test_annuity_matches_sum_of_payments():
    by_formula = R.annuity_pv(100, 0.05, 10)
    by_sum = R.npv([100] * 10, range(1, 11), 0.05)
    assert by_formula == pytest.approx(by_sum)


def test_irr_recovers_rate():
    flows = [-1000, 300, 400, 500]
    rate = R.irr(flows, [0, 1, 2, 3])
    assert R.npv(flows, [0, 1, 2, 3], rate) == pytest.approx(0, abs=1e-8)


def test_indifference_rate_makes_plans_equal():
    a, b, t = [13, 11, 9, 7], [8, 10, 12, 14], [1, 2, 3, 4]
    x = R.indifference_rate(a, b, t)
    assert R.npv(a, t, x) == pytest.approx(R.npv(b, t, x), abs=1e-9)


def test_bond_at_par_when_yield_equals_coupon():
    assert R.bond_price(100, 0.05, 10, 0.05) == pytest.approx(100)
    assert R.bond_price(100, 0.05, 10, 0.05, freq=2) == pytest.approx(100)


def test_ytm_inverts_price():
    p = R.bond_price(100, 0.04, 7, 0.0525, freq=2)
    assert R.bond_ytm(p, 100, 0.04, 7, freq=2) == pytest.approx(0.0525, abs=1e-10)


def test_zero_coupon_duration_equals_maturity():
    assert R.macaulay_duration(100, 0.0, 5, 0.04) == pytest.approx(5)


def test_duration_predicts_small_price_change():
    p0 = R.bond_price(100, 0.06, 10, 0.05)
    md = R.modified_duration(100, 0.06, 10, 0.05)
    dy = 0.0001
    predicted = -md * dy * p0
    actual = R.bond_price(100, 0.06, 10, 0.05 + dy) - p0
    assert actual == pytest.approx(predicted, rel=1e-3)
    assert R.dv01(100, 0.06, 10, 0.05) == pytest.approx(md * p0 * 1e-4, rel=1e-4)
