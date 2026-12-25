"""Interest rates, time value of money and bonds.

Course link: Module 1 (rate conventions, present/future value, indifference
rates, bond prices, yields) and the bond-risk part of Module 3 (duration, DV01).

Conventions
-----------
* Rates are decimals: 5% is 0.05.
* Time is in years.
* ``m`` is the number of compounding periods per year. Use ``m=math.inf``
  for continuous compounding.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

CONTINUOUS = math.inf


# --------------------------------------------------------------------------
# Rate conventions
# --------------------------------------------------------------------------
def growth_factor(rate: float, t: float, m: float = 1) -> float:
    """How much 1 unit grows to after ``t`` years at ``rate`` compounded ``m`` times a year."""
    if m == CONTINUOUS:
        return math.exp(rate * t)
    return (1 + rate / m) ** (m * t)


def effective_annual_rate(rate: float, m: float) -> float:
    """Effective annual rate (EAR) of a nominal rate compounded ``m`` times a year."""
    return growth_factor(rate, 1.0, m) - 1


def nominal_from_ear(ear: float, m: float) -> float:
    """Nominal rate compounded ``m`` times a year that gives the effective annual rate ``ear``."""
    if m == CONTINUOUS:
        return math.log1p(ear)
    return m * ((1 + ear) ** (1 / m) - 1)


def convert_rate(rate: float, m_from: float, m_to: float) -> float:
    """Re-quote a rate from one compounding frequency to another (same growth over a year)."""
    return nominal_from_ear(effective_annual_rate(rate, m_from), m_to)


def discount_factor(rate: float, t: float, m: float = 1) -> float:
    """Price today of 1 paid at time ``t``."""
    return 1.0 / growth_factor(rate, t, m)


# --------------------------------------------------------------------------
# Time value of money
# --------------------------------------------------------------------------
def future_value(pv: float, rate: float, t: float, m: float = 1) -> float:
    return pv * growth_factor(rate, t, m)


def present_value(fv: float, rate: float, t: float, m: float = 1) -> float:
    return fv * discount_factor(rate, t, m)


def npv(cashflows: Sequence[float], times: Sequence[float], rate: float, m: float = 1) -> float:
    """Present value of a list of cash flows paid at ``times``."""
    return float(sum(cf * discount_factor(rate, t, m) for cf, t in zip(cashflows, times)))


def annuity_pv(payment: float, rate: float, n: int, m: float = 1, due: bool = False) -> float:
    """Present value of ``n`` equal payments, one per period (``m`` periods a year)."""
    r = rate / m
    pv = payment * n if r == 0 else payment * (1 - (1 + r) ** -n) / r
    return pv * (1 + r) if due else pv


def solve_rate(
    f: Callable[[float], float],
    lo: float = -0.99,
    hi: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> float:
    """Find the rate where ``f(rate) = 0`` by bisection.

    The bracket ``[lo, hi]`` is widened until the sign changes. Bisection is
    slower than Newton's method but it never jumps out of the valid range,
    which matters for yields and internal rates of return.
    """
    f_lo, f_hi = f(lo), f(hi)
    widen = 0
    while f_lo * f_hi > 0:
        hi = hi * 2 + 1
        f_hi = f(hi)
        widen += 1
        if widen > 60:
            raise ValueError("No sign change found: the rate does not exist in this range.")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if abs(f_mid) < tol or (hi - lo) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def irr(cashflows: Sequence[float], times: Sequence[float], m: float = 1) -> float:
    """Internal rate of return: the rate that makes the NPV of the cash flows zero."""
    return solve_rate(lambda r: npv(cashflows, times, r, m))


def indifference_rate(
    flows_a: Sequence[float], flows_b: Sequence[float], times: Sequence[float], m: float = 1
) -> float:
    """Discount rate at which two payment plans are worth the same today.

    Below this rate the plan with more money later is worth more; above it the
    plan with more money sooner wins.
    """
    diff = [b - a for a, b in zip(flows_a, flows_b)]
    return irr(diff, times, m)


# --------------------------------------------------------------------------
# Bonds
# --------------------------------------------------------------------------
def bond_cashflows(
    face: float, coupon_rate: float, maturity: float, freq: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Payment times and amounts of a plain fixed-coupon bond (first coupon one period from now)."""
    n = int(round(maturity * freq))
    if n <= 0:
        raise ValueError("maturity must be at least one coupon period")
    times = np.arange(1, n + 1) / freq
    cfs = np.full(n, face * coupon_rate / freq)
    cfs[-1] += face
    return times, cfs


def bond_price(face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 1) -> float:
    """Price from yield to maturity (yield compounded ``freq`` times a year)."""
    times, cfs = bond_cashflows(face, coupon_rate, maturity, freq)
    return float(np.sum(cfs * (1 + ytm / freq) ** (-times * freq)))


def bond_ytm(price: float, face: float, coupon_rate: float, maturity: float, freq: int = 1) -> float:
    """Yield to maturity: the single rate that discounts the bond's cash flows to its price."""
    return solve_rate(lambda y: bond_price(face, coupon_rate, maturity, y, freq) - price)


def macaulay_duration(face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 1) -> float:
    """Present-value-weighted average time to the bond's cash flows, in years."""
    times, cfs = bond_cashflows(face, coupon_rate, maturity, freq)
    pv = cfs * (1 + ytm / freq) ** (-times * freq)
    return float(np.sum(times * pv) / np.sum(pv))


def modified_duration(face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 1) -> float:
    """Percentage price change for a 1.00 (100%) change in yield, with the sign flipped."""
    return macaulay_duration(face, coupon_rate, maturity, ytm, freq) / (1 + ytm / freq)


def dv01(face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 1) -> float:
    """Money lost when the yield rises by one basis point (0.01%), from a central difference."""
    bp = 1e-4
    up = bond_price(face, coupon_rate, maturity, ytm + bp, freq)
    down = bond_price(face, coupon_rate, maturity, ytm - bp, freq)
    return (down - up) / 2


def convexity(face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 1) -> float:
    """Second-order price sensitivity to yield (numerical)."""
    h = 1e-4
    p0 = bond_price(face, coupon_rate, maturity, ytm, freq)
    up = bond_price(face, coupon_rate, maturity, ytm + h, freq)
    down = bond_price(face, coupon_rate, maturity, ytm - h, freq)
    return (up + down - 2 * p0) / (p0 * h * h)
