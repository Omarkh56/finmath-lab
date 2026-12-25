"""Forward and futures contracts.

Course link: Modules 1 and 3 (forward prices with dividends, currencies and
commodities, value of an existing forward, cash-and-carry arbitrage, futures
margin accounts).

All prices use a discount factor ``df = D(0, T)`` so the same formula works
whatever compounding the market uses. ``math.exp(-r * T)`` or
``(1 + r) ** -T`` both give a valid ``df``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def forward_price(spot: float, df: float, pv_income: float = 0.0, pv_costs: float = 0.0) -> float:
    """No-arbitrage forward price.

    Buy the asset today, finance it by borrowing, collect any income (dividends,
    coupons), pay any costs (storage). At ``T`` you own the asset, so the fair
    delivery price is the amount you owe:

        F0 = (spot - PV(income) + PV(costs)) / D(0, T)
    """
    return (spot - pv_income + pv_costs) / df


def forward_price_continuous(spot: float, r: float, T: float, q: float = 0.0, u: float = 0.0) -> float:
    """Forward price with continuous rates: ``spot * exp((r - q + u) * T)``.

    ``q`` = continuous dividend (or foreign interest / convenience) yield,
    ``u`` = continuous storage cost.
    """
    return spot * np.exp((r - q + u) * T)


def fx_forward(spot: float, df_domestic: float, df_foreign: float) -> float:
    """Covered interest parity. ``spot`` is in domestic currency per unit of foreign currency.

    Holding one unit of foreign currency earns the foreign rate, so it behaves
    like a stock paying a dividend yield: ``F0 = spot * D_foreign / D_domestic``.
    """
    return spot * df_foreign / df_domestic


def forward_value(current_forward: float, delivery_price: float, df: float, long: bool = True) -> float:
    """Value today of an existing forward with delivery price ``delivery_price``."""
    v = (current_forward - delivery_price) * df
    return v if long else -v


@dataclass
class ArbitrageTrade:
    strategy: str
    profit_at_maturity: float
    legs: list[str] = field(default_factory=list)


def forward_arbitrage(market_forward: float, spot: float, df: float, pv_income: float = 0.0, pv_costs: float = 0.0) -> ArbitrageTrade | None:
    """Spot a mispriced forward and describe the trade that locks in the gap.

    Returns ``None`` if the quote is fair.
    """
    fair = forward_price(spot, df, pv_income, pv_costs)
    gap = market_forward - fair
    if abs(gap) < 1e-10:
        return None
    if gap > 0:
        return ArbitrageTrade(
            "cash-and-carry",
            gap,
            ["borrow to buy the asset at spot", "sell the forward at the market price",
             "deliver the asset at T and repay the loan"],
        )
    return ArbitrageTrade(
        "reverse cash-and-carry",
        -gap,
        ["short the asset and invest the proceeds", "buy the forward at the market price",
         "take delivery at T and close the short"],
    )


@dataclass
class MarginHistory:
    balance: np.ndarray       # balance at the end of each day, after any top-up
    daily_pnl: np.ndarray
    margin_calls: np.ndarray  # amount deposited each day (0 if no call)


def margin_account(
    settlement_prices: Sequence[float],
    entry_price: float,
    contracts: int,
    contract_size: float,
    initial_margin: float,
    maintenance_margin: float,
    long: bool = True,
) -> MarginHistory:
    """Daily marking-to-market of a futures position.

    Each day the gain or loss is added to the account. If the balance falls
    below the maintenance margin, the trader must top it back up to the
    initial margin (the margin call).
    """
    sign = 1 if long else -1
    prices = np.asarray(settlement_prices, dtype=float)
    prev = np.concatenate([[entry_price], prices[:-1]])
    pnl = sign * (prices - prev) * contracts * contract_size
    balance = np.empty_like(prices)
    calls = np.zeros_like(prices)
    b = initial_margin
    for i, p in enumerate(pnl):
        b += p
        if b < maintenance_margin:
            calls[i] = initial_margin - b
            b = initial_margin
        balance[i] = b
    return MarginHistory(balance, pnl, calls)
