"""Return, risk and portfolio choice.

Course link: Module 2 (average returns, variance and covariance, two- and
many-asset portfolios, global minimum variance, efficient frontier, capital
allocation line, tangency portfolio, CAPM, single-index regression,
performance measures).

Shapes
------
* ``returns``: array of shape (periods, assets)
* ``mu``: expected returns, shape (assets,)
* ``cov``: covariance matrix, shape (assets, assets)

The closed-form frontier allows short positions (negative weights), the
same as the course formulas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# Single-asset statistics
# --------------------------------------------------------------------------
def arithmetic_mean(returns) -> float:
    return float(np.mean(returns))


def geometric_mean(returns) -> float:
    """Average growth rate per period: ``(prod(1 + r)) ** (1/n) - 1``."""
    r = np.asarray(returns, dtype=float)
    return float(np.exp(np.mean(np.log1p(r))) - 1)


def variance_drag(returns) -> float:
    """Gap between arithmetic and geometric mean (roughly half the variance)."""
    return arithmetic_mean(returns) - geometric_mean(returns)


def annualize_return(periodic: float, periods_per_year: int) -> float:
    return (1 + periodic) ** periods_per_year - 1


def annualize_vol(periodic_vol: float, periods_per_year: int) -> float:
    """Volatility grows with the square root of time when returns are independent."""
    return periodic_vol * math.sqrt(periods_per_year)


def estimate(returns, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean vector and covariance matrix.

    ``ddof=1`` divides by n - 1 (standard sample estimate); the course's
    historical variance divides by n, which is ``ddof=0``.
    """
    r = np.asarray(returns, dtype=float)
    return r.mean(axis=0), np.cov(r, rowvar=False, ddof=ddof)


# --------------------------------------------------------------------------
# Portfolios
# --------------------------------------------------------------------------
def portfolio_return(w, mu) -> float:
    return float(np.dot(w, mu))


def portfolio_vol(w, cov) -> float:
    w = np.asarray(w, dtype=float)
    return float(np.sqrt(w @ cov @ w))


def two_asset_gmv_weight(vol_1: float, vol_2: float, corr: float) -> float:
    """Weight in asset 1 of the lowest-risk mix of two assets (course formula)."""
    cov12 = corr * vol_1 * vol_2
    return (vol_2**2 - cov12) / (vol_1**2 + vol_2**2 - 2 * cov12)


def gmv_weights(cov) -> np.ndarray:
    """Global minimum variance weights: ``inv(cov) @ 1``, scaled to sum to one."""
    ones = np.ones(len(cov))
    x = np.linalg.solve(cov, ones)
    return x / x.sum()


def gmv_return(mu, cov) -> float:
    return portfolio_return(gmv_weights(cov), mu)


def tangency_weights(mu, cov, rf: float) -> np.ndarray:
    """Risky portfolio with the highest Sharpe ratio: ``inv(cov) @ (mu - rf)``, scaled to sum to one.

    The tangency point sits on the efficient (upper) frontier only when the
    risk-free rate is below the minimum-variance portfolio's return. Otherwise
    the same formula lands on the lower, inefficient branch, so we refuse.
    """
    mu = np.asarray(mu, dtype=float)
    if rf >= gmv_return(mu, cov):
        raise ValueError(
            "risk-free rate is at or above the minimum-variance return: "
            "no tangency portfolio on the efficient frontier"
        )
    x = np.linalg.solve(cov, mu - rf)
    return x / x.sum()


def _frontier_constants(mu, cov):
    ones = np.ones(len(mu))
    inv_1 = np.linalg.solve(cov, ones)
    inv_mu = np.linalg.solve(cov, mu)
    a = ones @ inv_1
    b = ones @ inv_mu
    c = mu @ inv_mu
    return inv_1, inv_mu, a, b, c, a * c - b * b


def min_variance_weights(mu, cov, target_return: float) -> np.ndarray:
    """Lowest-risk weights that reach ``target_return`` (two-fund theorem, closed form)."""
    mu = np.asarray(mu, dtype=float)
    inv_1, inv_mu, a, b, c, d = _frontier_constants(mu, cov)
    return ((c - b * target_return) * inv_1 + (a * target_return - b) * inv_mu) / d


def efficient_frontier(mu, cov, n_points: int = 200, max_return: float | None = None):
    """Expected returns and volatilities along the efficient (upper) frontier."""
    mu = np.asarray(mu, dtype=float)
    _, _, a, b, c, d = _frontier_constants(mu, cov)
    r_gmv = b / a
    top = max_return if max_return is not None else max(mu.max(), r_gmv) * 1.5
    targets = np.linspace(r_gmv, top, n_points)
    vols = np.sqrt((a * targets**2 - 2 * b * targets + c) / d)
    return targets, vols


# --------------------------------------------------------------------------
# Capital allocation line
# --------------------------------------------------------------------------
def cal_weight_for_risk_aversion(exp_return: float, vol: float, rf: float, risk_aversion: float) -> float:
    """Share of wealth in the risky portfolio that maximises ``E[r] - 0.5 * A * variance``."""
    return (exp_return - rf) / (risk_aversion * vol**2)


def cal_weight_for_target_vol(target_vol: float, vol: float) -> float:
    """Share in the risky portfolio that gives a chosen total volatility (risk-free asset has none)."""
    return target_vol / vol


# --------------------------------------------------------------------------
# CAPM and regression
# --------------------------------------------------------------------------
def capm_expected_return(rf: float, beta: float, market_return: float) -> float:
    return rf + beta * (market_return - rf)


def beta_from_cov(cov_with_market: float, market_var: float) -> float:
    return cov_with_market / market_var


@dataclass
class RegressionResult:
    alpha: float
    beta: float
    r_squared: float
    residual_vol: float
    alpha_t_stat: float
    n: int

    @property
    def systematic_share(self) -> float:
        """Share of the asset's variance explained by the market."""
        return self.r_squared


def single_index_regression(asset_excess, market_excess) -> RegressionResult:
    """Ordinary least squares of asset excess returns on market excess returns."""
    y = np.asarray(asset_excess, dtype=float)
    x = np.asarray(market_excess, dtype=float)
    n = len(y)
    x_bar, y_bar = x.mean(), y.mean()
    sxx = np.sum((x - x_bar) ** 2)
    beta = np.sum((x - x_bar) * (y - y_bar)) / sxx
    alpha = y_bar - beta * x_bar
    resid = y - alpha - beta * x
    sse = np.sum(resid**2)
    sst = np.sum((y - y_bar) ** 2)
    s2 = sse / (n - 2)
    se_alpha = math.sqrt(s2 * (1 / n + x_bar**2 / sxx))
    return RegressionResult(
        alpha=float(alpha),
        beta=float(beta),
        r_squared=float(1 - sse / sst),
        residual_vol=float(math.sqrt(s2)),
        alpha_t_stat=float(alpha / se_alpha),
        n=n,
    )


# --------------------------------------------------------------------------
# Performance measures
# --------------------------------------------------------------------------
def sharpe_ratio(exp_return: float, vol: float, rf: float) -> float:
    """Excess return per unit of total risk."""
    return (exp_return - rf) / vol


def treynor_ratio(exp_return: float, beta: float, rf: float) -> float:
    """Excess return per unit of market risk."""
    return (exp_return - rf) / beta


def jensens_alpha(exp_return: float, beta: float, rf: float, market_return: float) -> float:
    """Return above what CAPM says the beta deserves."""
    return exp_return - capm_expected_return(rf, beta, market_return)


def information_ratio(alpha: float, residual_vol: float) -> float:
    """Alpha per unit of risk that could have been diversified away."""
    return alpha / residual_vol
