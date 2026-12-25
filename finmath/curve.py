"""Discount curves, bootstrapping, forward rates, FRAs and interest rate swaps.

Course link: Module 3 (discount factors, zero rates, bootstrapping from coupon
bonds, forward rates, pricing off the curve, FRAs, par swap rates, swap value,
DV01).

The curve stores discount factors ``D(0, t)`` and interpolates them
log-linearly, which is the same as assuming a constant forward rate between
two pillars. Everything else (zero rates, forward rates, par rates) is read
off the discount factors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .rates import CONTINUOUS, bond_cashflows


class DiscountCurve:
    """A term structure of discount factors ``D(0, t)``."""

    def __init__(self, times: Sequence[float], dfs: Sequence[float]):
        t = np.asarray(times, dtype=float)
        d = np.asarray(dfs, dtype=float)
        if t.ndim != 1 or t.shape != d.shape or len(t) == 0:
            raise ValueError("times and dfs must be 1-D arrays of the same, non-zero length")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("times must be positive and strictly increasing")
        if np.any(d <= 0):
            raise ValueError("discount factors must be positive")
        self.pillars = t
        self.pillar_dfs = d
        self._t = np.concatenate([[0.0], t])
        self._log_d = np.concatenate([[0.0], np.log(d)])

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_zero_rates(cls, times: Sequence[float], rates: Sequence[float], m: float = 1) -> "DiscountCurve":
        times = np.asarray(times, dtype=float)
        rates = np.asarray(rates, dtype=float)
        if m == CONTINUOUS:
            dfs = np.exp(-rates * times)
        else:
            dfs = (1 + rates / m) ** (-m * times)
        return cls(times, dfs)

    # ---- reading the curve ---------------------------------------------------
    def df(self, t):
        """Discount factor at time(s) ``t``. Flat forward beyond the last pillar."""
        t_arr = np.asarray(t, dtype=float)
        log_d = np.interp(t_arr, self._t, self._log_d)
        beyond = t_arr > self._t[-1]
        if np.any(beyond):
            slope = (self._log_d[-1] - self._log_d[-2]) / (self._t[-1] - self._t[-2])
            log_d = np.where(beyond, self._log_d[-1] + slope * (t_arr - self._t[-1]), log_d)
        out = np.exp(log_d)
        return float(out) if out.ndim == 0 else out

    def zero_rate(self, t, m: float = 1):
        """Zero (spot) rate for maturity ``t``, compounded ``m`` times a year."""
        t = np.asarray(t, dtype=float)
        d = np.asarray(self.df(t))
        if m == CONTINUOUS:
            z = -np.log(d) / t
        else:
            z = m * (d ** (-1 / (m * t)) - 1)
        return float(z) if z.ndim == 0 else z

    def forward_rate(self, t1: float, t2: float, m: float = 1) -> float:
        """Rate agreed today for borrowing from ``t1`` to ``t2`` (compounded ``m`` times a year)."""
        if t2 <= t1:
            raise ValueError("t2 must be after t1")
        growth = self.df(t1) / self.df(t2)
        tau = t2 - t1
        if m == CONTINUOUS:
            return math.log(growth) / tau
        return m * (growth ** (1 / (m * tau)) - 1)

    def simple_forward_rate(self, t1: float, t2: float) -> float:
        """Simply-compounded forward rate (the rate used by FRAs and floating legs)."""
        tau = t2 - t1
        return (self.df(t1) / self.df(t2) - 1) / tau

    def annuity(self, maturity: float, freq: int = 1) -> float:
        """Value of receiving 1 per year, paid in ``freq`` instalments, until ``maturity``."""
        n = int(round(maturity * freq))
        times = np.arange(1, n + 1) / freq
        return float(np.sum(self.df(times)) / freq)

    def par_rate(self, maturity: float, freq: int = 1) -> float:
        """Coupon rate that makes a bond (or the fixed leg of a swap) worth exactly par."""
        return (1 - self.df(maturity)) / self.annuity(maturity, freq)

    def price(self, cashflows: Iterable[float], times: Iterable[float]) -> float:
        """Value today of any list of known cash flows."""
        cfs = np.asarray(list(cashflows), dtype=float)
        ts = np.asarray(list(times), dtype=float)
        return float(np.sum(cfs * self.df(ts)))

    def bond_price(self, face: float, coupon_rate: float, maturity: float, freq: int = 1) -> float:
        times, cfs = bond_cashflows(face, coupon_rate, maturity, freq)
        return self.price(cfs, times)

    def __repr__(self) -> str:
        pts = ", ".join(f"{t:g}y: {d:.6f}" for t, d in zip(self.pillars, self.pillar_dfs))
        return f"DiscountCurve({pts})"


# --------------------------------------------------------------------------
# Bootstrapping
# --------------------------------------------------------------------------
@dataclass
class BondQuote:
    """A market quote for a fixed-coupon bond."""

    price: float
    coupon_rate: float
    maturity: float
    freq: int = 1
    face: float = 100.0


def bootstrap(quotes: Sequence[BondQuote]) -> DiscountCurve:
    """Build a discount curve from bond prices, shortest maturity first.

    For each bond, every coupon before maturity is already priced by the
    discount factors found so far, so the only unknown is ``D(0, maturity)``:

        price = sum(coupon_i * D(0, t_i) for earlier dates) + final_payment * D(0, maturity)

    If some coupons fall between the last known pillar and the bond's maturity
    (a 7-year bond after a 5-year one), their discount factors depend on the
    unknown one through the interpolation, so ``D(0, maturity)`` is found by
    bisection instead.
    """
    quotes = sorted(quotes, key=lambda q: q.maturity)
    times: list[float] = []
    dfs: list[float] = []
    for q in quotes:
        t, cfs = bond_cashflows(q.face, q.coupon_rate, q.maturity, q.freq)
        if times and abs(t[-1] - times[-1]) < 1e-12:
            raise ValueError(f"Two quotes share the maturity {q.maturity}y.")
        earlier_t, earlier_cf = t[:-1], cfs[:-1]
        gap = len(earlier_t) > 0 and (not times or earlier_t.max() > times[-1] + 1e-12)
        if not gap:
            known = DiscountCurve(times, dfs).price(earlier_cf, earlier_t) if len(earlier_t) else 0.0
            d_T = (q.price - known) / cfs[-1]
        else:
            def mispricing(d):
                return DiscountCurve(times + [float(t[-1])], dfs + [d]).price(cfs, t) - q.price

            lo, hi = 1e-8, (dfs[-1] if dfs else 1.0) * 1.5
            if mispricing(lo) > 0 or mispricing(hi) < 0:
                raise ValueError(f"No discount factor reprices the {q.maturity}y quote.")
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if mispricing(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            d_T = 0.5 * (lo + hi)
        if d_T <= 0:
            raise ValueError(f"Quote at {q.maturity}y implies a negative discount factor (arbitrage).")
        times.append(float(t[-1]))
        dfs.append(float(d_T))
    return DiscountCurve(times, dfs)


def bootstrap_from_par_rates(maturities: Sequence[float], par_rates: Sequence[float], freq: int = 1) -> DiscountCurve:
    """Bootstrap from par yields (or par swap rates): each instrument is priced at 100."""
    quotes = [BondQuote(100.0, c, T, freq) for T, c in zip(maturities, par_rates)]
    return bootstrap(quotes)


# --------------------------------------------------------------------------
# FRAs and swaps
# --------------------------------------------------------------------------
def year_fraction(days: float, basis: str = "ACT/360") -> float:
    """Day-count fraction. ``ACT/360`` is used for most money-market rates, ``ACT/365`` for some others."""
    basis = basis.upper()
    if basis == "ACT/360":
        return days / 360
    if basis in ("ACT/365", "ACT/365F"):
        return days / 365
    raise ValueError(f"Unknown day-count basis: {basis}")


def fra_value(curve: DiscountCurve, notional: float, fixed_rate: float, t1: float, t2: float, pay_fixed: bool = True) -> float:
    """Value today of a forward rate agreement on the period ``t1``–``t2``.

    The side that pays the fixed rate gains when the forward rate is above it:
    value = notional * (t2 - t1) * (forward - fixed) * D(0, t2).
    """
    f = curve.simple_forward_rate(t1, t2)
    v = notional * (t2 - t1) * (f - fixed_rate) * curve.df(t2)
    return v if pay_fixed else -v


def par_swap_rate(curve: DiscountCurve, maturity: float, freq: int = 1) -> float:
    """Fixed rate that makes a new swap worth zero to both sides."""
    return curve.par_rate(maturity, freq)


def swap_value(
    curve: DiscountCurve,
    notional: float,
    fixed_rate: float,
    maturity: float,
    freq: int = 1,
    pay_fixed: bool = True,
) -> float:
    """Value of a swap at a reset date.

    Floating leg (with notional swapped at the end) is worth par at a reset date,
    so its value without the notional is ``notional * (1 - D(0, T))``.
    Fixed leg = ``notional * fixed_rate * annuity``.
    """
    floating = notional * (1 - curve.df(maturity))
    fixed = notional * fixed_rate * curve.annuity(maturity, freq)
    v = floating - fixed
    return v if pay_fixed else -v


def swap_dv01(curve: DiscountCurve, notional: float, maturity: float, freq: int = 1) -> float:
    """Change in swap value for a 1 basis point change in the fixed rate (notional * annuity * 0.0001)."""
    return notional * curve.annuity(maturity, freq) * 1e-4
