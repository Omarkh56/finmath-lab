"""Textbook numbers are from Hull, Options, Futures, and Other Derivatives (classic examples)."""
import math

import numpy as np
import pytest

from finmath import options as O


def test_black_scholes_textbook_example():
    # S=42, K=40, r=10%, vol=20%, T=0.5 -> call 4.76, put 0.81
    assert O.black_scholes(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert O.black_scholes(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


def test_one_step_replication_textbook_example():
    # S=20, u=1.1, d=0.9, K=21, r=12%, 3 months -> call 0.633, hold 0.25 shares
    rep = O.one_period_replication(20, 1.1, 0.9, math.exp(0.12 * 0.25), lambda s: max(s - 21, 0))
    assert rep.price == pytest.approx(0.633, abs=0.001)
    assert rep.delta == pytest.approx(0.25)
    p = rep.p_star
    assert rep.price == pytest.approx((p * 1 + (1 - p) * 0) / math.exp(0.03))


def test_two_step_put_european_and_american():
    # S=50, K=52, u=1.2, d=0.8, r=5%, two 1-year steps -> 4.1923 (European), 5.0894 (American)
    eu = O.binomial_price(50, 52, 2, 2, r=0.05, u=1.2, d=0.8, kind="put")
    am = O.binomial_price(50, 52, 2, 2, r=0.05, u=1.2, d=0.8, kind="put", american=True)
    assert eu.price == pytest.approx(4.1923, abs=1e-3)
    assert am.price == pytest.approx(5.0894, abs=1e-3)


def test_tree_converges_to_black_scholes():
    bs = O.black_scholes(100, 105, 1, 0.04, 0.25)
    tree = O.binomial_price(100, 105, 1, 2000, r=0.04, sigma=0.25)
    assert tree.price == pytest.approx(bs, abs=0.01)


def test_tree_greeks_close_to_black_scholes():
    g = O.bs_greeks(100, 100, 1, 0.05, 0.2)
    tree = O.binomial_price(100, 100, 1, 1000, r=0.05, sigma=0.2)
    assert tree.delta == pytest.approx(g.delta, abs=0.005)
    assert tree.gamma == pytest.approx(g.gamma, abs=0.001)
    assert tree.theta == pytest.approx(g.theta, abs=0.05)


def test_put_call_parity_holds_for_black_scholes():
    S, K, T, r, v = 100, 95, 0.75, 0.03, 0.3
    c = O.black_scholes(S, K, T, r, v)
    p = O.black_scholes(S, K, T, r, v, "put")
    assert O.parity_call(p, S, K, math.exp(-r * T)) == pytest.approx(c)
    assert O.parity_arbitrage(c, p, S, K, math.exp(-r * T)) is None


def test_parity_arbitrage_profit():
    arb = O.parity_arbitrage(call=10, put=5, spot=100, strike=100, df=0.97)
    # call - put = 5 but stock - PV(K) = 3 -> 2 locked in today by selling the call side
    assert arb.profit_today == pytest.approx(2)
    assert arb.legs[0] == "sell the call"


def test_american_call_no_dividend_equals_european():
    eu = O.binomial_price(100, 100, 1, 500, r=0.05, sigma=0.3)
    am = O.binomial_price(100, 100, 1, 500, r=0.05, sigma=0.3, american=True)
    assert am.price == pytest.approx(eu.price, abs=1e-10)


def test_american_put_worth_more_than_european():
    eu = O.binomial_price(100, 110, 1, 500, r=0.08, sigma=0.2, kind="put")
    am = O.binomial_price(100, 110, 1, 500, r=0.08, sigma=0.2, kind="put", american=True)
    assert am.price > eu.price


def test_no_arbitrage_condition_enforced():
    with pytest.raises(ValueError):
        O.risk_neutral_prob(1.1, 0.9, 1.15)


def test_strategy_shapes():
    S = np.array([60.0, 100.0, 140.0])
    pp = O.strategy_payoff(S, O.protective_put(100, 90, 3))
    assert pp.tolist() == [90, 100, 140]          # floor at the strike
    cc = O.strategy_payoff(S, O.covered_call(100, 110, 4))
    assert cc.tolist() == [60, 100, 110]          # capped at the strike
    col = O.strategy_payoff(S, O.collar(100, 90, 3, 110, 3))
    assert col.tolist() == [90, 100, 110]
    assert O.strategy_profit(S, O.collar(100, 90, 3, 110, 3)).tolist() == [-10, 0, 10]


def test_delta_hedge_error_shrinks_with_rebalancing():
    coarse = O.simulate_delta_hedge(100, 100, 0.25, 0.03, 0.2, n_rebalance=4, n_paths=4000)
    fine = O.simulate_delta_hedge(100, 100, 0.25, 0.03, 0.2, n_rebalance=64, n_paths=4000)
    assert fine.std() < coarse.std() / 2.5     # theory: about 1/4 with 16x more trades
    assert abs(fine.mean()) < 0.05             # hedged position earns about nothing
