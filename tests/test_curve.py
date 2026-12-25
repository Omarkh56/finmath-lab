import pytest

from finmath import curve as C
from finmath.rates import CONTINUOUS

QUOTES = [
    C.BondQuote(97.0, 0.00, 1),
    C.BondQuote(99.5, 0.04, 2),
    C.BondQuote(100.2, 0.05, 3),
    C.BondQuote(98.0, 0.045, 4),
]


def test_bootstrap_reprices_every_input_bond():
    curve = C.bootstrap(QUOTES)
    for q in QUOTES:
        assert curve.bond_price(q.face, q.coupon_rate, q.maturity, q.freq) == pytest.approx(q.price, abs=1e-10)


def test_first_pillar_is_zero_coupon_price():
    curve = C.bootstrap(QUOTES)
    assert curve.df(1) == pytest.approx(0.97)


def test_par_rates_are_recovered_even_with_gaps():
    # Treasury-style quotes skip maturities (no 4y, 6y, 8y, 9y)
    mats, pars = [1, 2, 3, 5, 7, 10], [0.03, 0.032, 0.035, 0.038, 0.04, 0.041]
    curve = C.bootstrap_from_par_rates(mats, pars)
    for t, c in zip(mats, pars):
        assert curve.par_rate(t) == pytest.approx(c, abs=1e-10)


def test_semiannual_bonds_bootstrap():
    quotes = [C.BondQuote(98.5, 0.0, 0.5, 2), C.BondQuote(99.0, 0.03, 1.0, 2), C.BondQuote(100.4, 0.045, 2.0, 2)]
    curve = C.bootstrap(quotes)
    for q in quotes:
        assert curve.bond_price(q.face, q.coupon_rate, q.maturity, q.freq) == pytest.approx(q.price, abs=1e-8)


def test_bootstrap_rejects_duplicate_maturity():
    with pytest.raises(ValueError):
        C.bootstrap([C.BondQuote(97, 0.0, 1), C.BondQuote(99, 0.02, 1)])


def test_forward_rates_link_zero_rates():
    curve = C.DiscountCurve.from_zero_rates([1, 2, 3], [0.03, 0.035, 0.04])
    f12 = curve.forward_rate(1, 2)
    assert (1.03) * (1 + f12) == pytest.approx(1.035**2)


def test_continuous_zero_rate_round_trip():
    curve = C.DiscountCurve.from_zero_rates([0.5, 1, 2], [0.02, 0.025, 0.03], m=CONTINUOUS)
    assert curve.zero_rate(1, m=CONTINUOUS) == pytest.approx(0.025)


def test_interpolation_is_flat_forward():
    curve = C.DiscountCurve.from_zero_rates([1, 3], [0.03, 0.04], m=CONTINUOUS)
    # same continuous forward on every sub-period of [1, 3]
    assert curve.forward_rate(1, 2, m=CONTINUOUS) == pytest.approx(curve.forward_rate(2, 3, m=CONTINUOUS))


def test_new_swap_at_par_rate_is_worth_zero():
    curve = C.bootstrap(QUOTES)
    k = C.par_swap_rate(curve, 4)
    assert C.swap_value(curve, 10_000_000, k, 4) == pytest.approx(0, abs=1e-6)


def test_payer_swap_gains_when_fixed_rate_is_below_par():
    curve = C.bootstrap(QUOTES)
    k = C.par_swap_rate(curve, 4)
    v = C.swap_value(curve, 1_000_000, k - 0.01, 4)
    assert v == pytest.approx(C.swap_dv01(curve, 1_000_000, 4) * 100)


def test_fra_at_forward_rate_is_worth_zero():
    curve = C.bootstrap(QUOTES)
    f = curve.simple_forward_rate(1, 2)
    assert C.fra_value(curve, 1e6, f, 1, 2) == pytest.approx(0, abs=1e-8)


def test_day_count():
    assert C.year_fraction(90) == pytest.approx(0.25)
    assert C.year_fraction(73, "ACT/365") == pytest.approx(0.2)
