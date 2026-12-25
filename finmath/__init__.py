"""finmath: financial mathematics from first principles.

Modules
-------
rates      interest rate conventions, time value of money, bonds, duration
curve      discount curves, bootstrapping, forward rates, FRAs, swaps
forwards   forward prices, currency forwards, arbitrage, futures margin
portfolio  return and risk, efficient frontier, CAPM, performance measures
options    payoffs, put-call parity, binomial trees, Black-Scholes, hedging
risk       Value at Risk, Expected Shortfall, backtesting
"""
from . import curve, forwards, options, portfolio, rates, risk

__all__ = ["rates", "curve", "forwards", "portfolio", "options", "risk"]
__version__ = "0.1.0"
