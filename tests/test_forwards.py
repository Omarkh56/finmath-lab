import math

import pytest

from finmath import forwards as F


def test_forward_with_dividend():
    # spot 50, dividend 1 in 3 months, 6-month forward, r = 5% continuous
    df_div, df_T = math.exp(-0.05 * 0.25), math.exp(-0.05 * 0.5)
    f = F.forward_price(50, df_T, pv_income=1 * df_div)
    assert f == pytest.approx((50 - df_div) * math.exp(0.025))


def test_discrete_and_continuous_agree_without_income():
    assert F.forward_price(100, math.exp(-0.04)) == pytest.approx(F.forward_price_continuous(100, 0.04, 1))


def test_covered_interest_parity():
    # USD per AED style quote: domestic rate 5%, foreign rate 4.5%, 1 year
    f = F.fx_forward(0.2723, 1 / 1.05, 1 / 1.045)
    assert f == pytest.approx(0.2723 * 1.05 / 1.045)


def test_new_forward_has_zero_value():
    f = F.forward_price(100, 0.96)
    assert F.forward_value(f, f, 0.96) == 0


def test_arbitrage_direction_and_profit():
    trade = F.forward_arbitrage(market_forward=108, spot=100, df=0.95)
    assert trade.strategy == "cash-and-carry"
    assert trade.profit_at_maturity == pytest.approx(108 - 100 / 0.95)
    trade = F.forward_arbitrage(market_forward=100, spot=100, df=0.95)
    assert trade.strategy == "reverse cash-and-carry"
    assert F.forward_arbitrage(100 / 0.95, 100, 0.95) is None


def test_margin_call_tops_back_to_initial():
    h = F.margin_account([99, 97, 95, 96], entry_price=100, contracts=1, contract_size=100,
                         initial_margin=1000, maintenance_margin=600)
    # day 3: balance 1000 - 100 - 200 - 200 = 500 < 600 -> call of 500
    assert h.margin_calls.tolist() == [0, 0, 500, 0]
    assert h.balance[-1] == pytest.approx(1100)
