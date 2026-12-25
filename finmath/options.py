"""Options: payoffs, strategies, put-call parity, binomial trees, Black-Scholes, Greeks, delta hedging.

Course link: Module 4 (payoffs and profit, protective put, covered call,
collar, put-call parity and its arbitrage, one-period replication,
risk-neutral probabilities, multi-step trees with calibration
``u = exp(vol * sqrt(dt))``, American early exercise, delta hedging, Greeks).

Black-Scholes is here as the limit the binomial tree converges to; the tests
use it to check the tree, and the tree to check it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

_vec_erf = np.vectorize(math.erf, otypes=[float])


def norm_cdf(x):
    """Standard normal cumulative distribution (scalar or array)."""
    if np.ndim(x) == 0:
        return 0.5 * (1 + math.erf(float(x) / math.sqrt(2)))
    return 0.5 * (1 + _vec_erf(np.asarray(x, dtype=float) / math.sqrt(2)))


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2 * math.pi)


# --------------------------------------------------------------------------
# Payoffs and strategies
# --------------------------------------------------------------------------
def call_payoff(S, K):
    return np.maximum(np.asarray(S, dtype=float) - K, 0.0)


def put_payoff(S, K):
    return np.maximum(K - np.asarray(S, dtype=float), 0.0)


@dataclass
class Leg:
    """One position in a strategy. ``qty`` is negative for a short position.

    kind: "call", "put", "stock" or "bond" (a zero-coupon bond paying ``strike`` at expiry).
    premium: price paid per unit today (received if ``qty`` is negative).
    """

    kind: str
    strike: float = 0.0
    qty: float = 1.0
    premium: float = 0.0


def strategy_payoff(S, legs: Sequence[Leg]):
    S = np.asarray(S, dtype=float)
    total = np.zeros_like(S)
    for leg in legs:
        if leg.kind == "call":
            pay = call_payoff(S, leg.strike)
        elif leg.kind == "put":
            pay = put_payoff(S, leg.strike)
        elif leg.kind == "stock":
            pay = S
        elif leg.kind == "bond":
            pay = np.full_like(S, leg.strike)
        else:
            raise ValueError(f"unknown leg kind {leg.kind!r}")
        total += leg.qty * pay
    return total


def strategy_profit(S, legs: Sequence[Leg], carry: float = 1.0):
    """Payoff minus the cost of setting up the strategy.

    ``carry`` grows today's premiums to expiry (``1 / D(0, T)``); leave it at 1
    to ignore the time value of the premiums, as many textbook diagrams do.
    """
    cost = sum(leg.qty * leg.premium for leg in legs)
    return strategy_payoff(S, legs) - cost * carry


def protective_put(spot: float, strike: float, put_premium: float) -> list[Leg]:
    return [Leg("stock", qty=1, premium=spot), Leg("put", strike, 1, put_premium)]


def covered_call(spot: float, strike: float, call_premium: float) -> list[Leg]:
    return [Leg("stock", qty=1, premium=spot), Leg("call", strike, -1, call_premium)]


def collar(spot: float, put_strike: float, put_premium: float, call_strike: float, call_premium: float) -> list[Leg]:
    return [
        Leg("stock", qty=1, premium=spot),
        Leg("put", put_strike, 1, put_premium),
        Leg("call", call_strike, -1, call_premium),
    ]


# --------------------------------------------------------------------------
# Put-call parity
# --------------------------------------------------------------------------
def parity_call(put: float, spot: float, strike: float, df: float, pv_div: float = 0.0) -> float:
    """European call price implied by a put with the same strike and expiry."""
    return put + spot - pv_div - strike * df


def parity_put(call: float, spot: float, strike: float, df: float, pv_div: float = 0.0) -> float:
    return call - spot + pv_div + strike * df


@dataclass
class ParityArbitrage:
    profit_today: float
    legs: list[str]


def parity_arbitrage(call: float, put: float, spot: float, strike: float, df: float, pv_div: float = 0.0) -> ParityArbitrage | None:
    """If call - put differs from spot - PV(div) - PV(strike), sell the expensive side and buy the cheap side.

    Both sides pay the same at expiry, so the price gap is locked in today.
    """
    gap = (call - put) - (spot - pv_div - strike * df)
    if abs(gap) < 1e-10:
        return None
    if gap > 0:
        return ParityArbitrage(gap, ["sell the call", "buy the put", "buy the stock",
                                     "borrow PV(strike) + PV(dividends)"])
    return ParityArbitrage(-gap, ["buy the call", "sell the put", "short the stock",
                                  "lend PV(strike) + PV(dividends)"])


# --------------------------------------------------------------------------
# One-period binomial model
# --------------------------------------------------------------------------
def risk_neutral_prob(u: float, d: float, R: float) -> float:
    """Probability that makes the stock earn the risk-free return on average.

    ``R`` is the gross risk-free return over one step (e.g. 1.02). Requires
    ``d < R < u``; otherwise the stock or the bond always wins (arbitrage).
    """
    if not d < R < u:
        raise ValueError(f"No-arbitrage needs d < R < u, got d={d}, R={R}, u={u}")
    return (R - d) / (u - d)


@dataclass
class Replication:
    delta: float   # shares held
    bond: float    # money in the risk-free asset (negative = borrowing)
    price: float
    p_star: float


def one_period_replication(S0: float, u: float, d: float, R: float, payoff: Callable[[float], float]) -> Replication:
    """Build the option from shares and a bond so it pays the same in both states."""
    Vu, Vd = float(payoff(S0 * u)), float(payoff(S0 * d))
    delta = (Vu - Vd) / (S0 * (u - d))
    bond = (Vu - delta * S0 * u) / R
    return Replication(delta, bond, delta * S0 + bond, risk_neutral_prob(u, d, R))


# --------------------------------------------------------------------------
# Multi-step binomial tree
# --------------------------------------------------------------------------
@dataclass
class TreeResult:
    price: float
    delta: float
    gamma: float | None
    theta: float | None
    u: float
    d: float
    p_star: float


def binomial_price(
    S0: float,
    K: float,
    T: float,
    steps: int,
    r: float | None = None,
    sigma: float | None = None,
    kind: str = "call",
    american: bool = False,
    q: float = 0.0,
    u: float | None = None,
    d: float | None = None,
    R: float | None = None,
) -> TreeResult:
    """Price a European or American option with a recombining binomial tree.

    Either give ``r`` (continuous) and ``sigma`` and the tree is calibrated
    with ``u = exp(sigma * sqrt(dt))``, ``d = 1/u``; or give ``u``, ``d`` and
    the gross per-step return ``R`` directly (textbook style).
    """
    dt = T / steps
    if u is None:
        if sigma is None:
            raise ValueError("give sigma or u")
        u = math.exp(sigma * math.sqrt(dt))
    if d is None:
        d = 1 / u
    if R is None:
        if r is None:
            raise ValueError("give r or R")
        R = math.exp(r * dt)
    p = risk_neutral_prob(u, d, R * math.exp(-q * dt))

    def exercise(S):
        return call_payoff(S, K) if kind == "call" else put_payoff(S, K)

    j = np.arange(steps + 1)
    S = S0 * u**j * d ** (steps - j)
    V = exercise(S)
    snapshots: dict[int, np.ndarray] = {}
    if steps in (1, 2):
        snapshots[steps] = V.copy()
    for i in range(steps - 1, -1, -1):
        V = (p * V[1:] + (1 - p) * V[:-1]) / R
        if american:
            j = np.arange(i + 1)
            V = np.maximum(V, exercise(S0 * u**j * d ** (i - j)))
        if i in (1, 2):
            snapshots[i] = V.copy()

    price = float(V[0])
    V1 = snapshots.get(1)
    delta = float((V1[1] - V1[0]) / (S0 * u - S0 * d)) if V1 is not None else float("nan")
    gamma = theta = None
    V2 = snapshots.get(2)
    if V2 is not None:
        Suu, Sud, Sdd = S0 * u * u, S0 * u * d, S0 * d * d
        d_up = (V2[2] - V2[1]) / (Suu - Sud)
        d_down = (V2[1] - V2[0]) / (Sud - Sdd)
        gamma = float((d_up - d_down) / (0.5 * (Suu - Sdd)))
        theta = float((V2[1] - price) / (2 * dt))
    return TreeResult(price, delta, gamma, theta, u, d, p)


# --------------------------------------------------------------------------
# Black-Scholes
# --------------------------------------------------------------------------
def _d1_d2(S, K, T, r, sigma, q):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def black_scholes(S, K, T, r, sigma, kind: str = "call", q: float = 0.0):
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * np.exp(-q * T) * norm_cdf(d1) - K * np.exp(-r * T) * norm_cdf(d2)
    return K * np.exp(-r * T) * norm_cdf(-d2) - S * np.exp(-q * T) * norm_cdf(-d1)


@dataclass
class Greeks:
    delta: float
    gamma: float
    vega: float    # per 1.00 change in volatility
    theta: float   # per year
    rho: float     # per 1.00 change in the rate


def bs_greeks(S, K, T, r, sigma, kind: str = "call", q: float = 0.0) -> Greeks:
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    pdf = float(norm_pdf(d1))
    gamma = eq * pdf / (S * sigma * math.sqrt(T))
    vega = S * eq * pdf * math.sqrt(T)
    decay = -S * eq * pdf * sigma / (2 * math.sqrt(T))
    if kind == "call":
        delta = eq * norm_cdf(d1)
        theta = decay - r * K * er * norm_cdf(d2) + q * S * eq * norm_cdf(d1)
        rho = K * T * er * norm_cdf(d2)
    else:
        delta = eq * (norm_cdf(d1) - 1)
        theta = decay + r * K * er * norm_cdf(-d2) - q * S * eq * norm_cdf(-d1)
        rho = -K * T * er * norm_cdf(-d2)
    return Greeks(float(delta), float(gamma), float(vega), float(theta), float(rho))


def bs_delta(S, K, T, r, sigma, kind: str = "call", q: float = 0.0):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    nd1 = norm_cdf(d1)
    return np.exp(-q * T) * (nd1 if kind == "call" else nd1 - 1)


# --------------------------------------------------------------------------
# Delta hedging
# --------------------------------------------------------------------------
def simulate_delta_hedge(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_rebalance: int,
    n_paths: int = 5000,
    mu: float | None = None,
    seed: int | None = 0,
) -> np.ndarray:
    """Sell one call at its Black-Scholes price and delta-hedge it.

    The stock follows a geometric Brownian motion with drift ``mu`` (the real
    world, default ``r``). The hedge is rebalanced ``n_rebalance`` times;
    cash earns ``r``. Returns the hedger's profit at expiry on each path.
    With continuous rebalancing it would be exactly zero; the spread
    shrinks roughly like ``1 / sqrt(n_rebalance)``.
    """
    rng = np.random.default_rng(seed)
    mu = r if mu is None else mu
    dt = T / n_rebalance
    S = np.full(n_paths, float(S0))
    premium = float(black_scholes(S0, K, T, r, sigma))
    delta = np.full(n_paths, float(bs_delta(S0, K, T, r, sigma)))
    cash = premium - delta * S
    growth = math.exp(r * dt)
    for i in range(1, n_rebalance + 1):
        z = rng.standard_normal(n_paths)
        S = S * np.exp((mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z)
        cash = cash * growth
        if i < n_rebalance:
            new_delta = bs_delta(S, K, T - i * dt, r, sigma)
            cash -= (new_delta - delta) * S
            delta = new_delta
    return cash + delta * S - call_payoff(S, K)
