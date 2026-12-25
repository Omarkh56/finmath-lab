"""Value at Risk and Expected Shortfall.

Course link: Module 5 (VaR and ES from a discrete distribution, including the
split at the boundary probability; normal and historical VaR; why ES is
subadditive and VaR is not).

Sign convention: inputs are returns or profits (gains positive). VaR and ES
are reported as positive numbers = losses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence

import numpy as np

_N = NormalDist()


# --------------------------------------------------------------------------
# Discrete distributions (exam style)
# --------------------------------------------------------------------------
def var_discrete(outcomes: Sequence[float], probs: Sequence[float], alpha: float = 0.95) -> float:
    """Smallest loss level ``l`` with P(loss <= l) >= alpha."""
    losses = -np.asarray(outcomes, dtype=float)
    p = np.asarray(probs, dtype=float)
    if not math.isclose(p.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("probabilities must sum to 1")
    order = np.argsort(losses)
    losses, p = losses[order], p[order]
    cdf = np.cumsum(p)
    idx = int(np.searchsorted(cdf, alpha - 1e-12))
    return float(losses[idx]) + 0.0  # + 0.0 turns -0.0 into 0.0


def es_discrete(outcomes: Sequence[float], probs: Sequence[float], alpha: float = 0.95) -> float:
    """Average loss in the worst ``1 - alpha`` of cases.

    When the VaR outcome straddles the cut-off, only the part of its
    probability that lies beyond ``alpha`` counts:

        ES = ( E[loss; loss > VaR] + VaR * (P(loss <= VaR) - alpha) ) / (1 - alpha)
    """
    v = var_discrete(outcomes, probs, alpha)
    losses = -np.asarray(outcomes, dtype=float)
    p = np.asarray(probs, dtype=float)
    beyond = losses > v
    tail = np.sum(losses[beyond] * p[beyond])
    boundary = np.sum(p[losses <= v]) - alpha
    return float((tail + v * boundary) / (1 - alpha))


# --------------------------------------------------------------------------
# Normal (parametric)
# --------------------------------------------------------------------------
def var_normal(mu: float, sigma: float, alpha: float = 0.95) -> float:
    return -mu + sigma * _N.inv_cdf(alpha)


def es_normal(mu: float, sigma: float, alpha: float = 0.95) -> float:
    z = _N.inv_cdf(alpha)
    return -mu + sigma * _N.pdf(z) / (1 - alpha)


# --------------------------------------------------------------------------
# Historical
# --------------------------------------------------------------------------
def var_historical(returns, alpha: float = 0.95) -> float:
    losses = -np.asarray(returns, dtype=float)
    return float(np.quantile(losses, alpha))


def es_historical(returns, alpha: float = 0.95) -> float:
    losses = -np.asarray(returns, dtype=float)
    v = np.quantile(losses, alpha)
    return float(losses[losses >= v].mean())


# --------------------------------------------------------------------------
# Backtesting
# --------------------------------------------------------------------------
@dataclass
class KupiecResult:
    exceptions: int
    observations: int
    expected: float
    lr_stat: float
    p_value: float

    @property
    def reject(self) -> bool:
        """True if the model is rejected at the 5% level."""
        return self.p_value < 0.05


def kupiec_test(exceptions: int, observations: int, alpha: float = 0.95) -> KupiecResult:
    """Proportion-of-failures test: is the number of VaR breaches consistent with ``1 - alpha``?"""
    p = 1 - alpha
    x, n = exceptions, observations
    phat = x / n

    def loglik(prob):
        a = (n - x) * math.log(1 - prob) if x < n else 0.0
        b = x * math.log(prob) if x > 0 else 0.0
        return a + b

    lr = -2 * (loglik(p) - loglik(phat))
    lr = max(lr, 0.0)
    p_value = math.erfc(math.sqrt(lr / 2))  # chi-square with 1 degree of freedom
    return KupiecResult(x, n, n * p, lr, p_value)


def rolling_var_backtest(returns, window: int = 250, alpha: float = 0.99, method: str = "historical"):
    """Forecast each day's VaR from the previous ``window`` days and count breaches."""
    r = np.asarray(returns, dtype=float)
    var = np.full(len(r), np.nan)
    for t in range(window, len(r)):
        hist = r[t - window:t]
        if method == "historical":
            var[t] = var_historical(hist, alpha)
        elif method == "normal":
            var[t] = var_normal(hist.mean(), hist.std(ddof=1), alpha)
        else:
            raise ValueError("method must be 'historical' or 'normal'")
    tested = ~np.isnan(var)
    breaches = (-r > var) & tested
    return var, breaches, kupiec_test(int(breaches.sum()), int(tested.sum()), alpha)
