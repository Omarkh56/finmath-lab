"""Run every part of the toolkit on one example and save the charts in figures/.

    python examples/demo.py              # live prices from Yahoo Finance if available
    python examples/demo.py --offline    # synthetic returns, no internet needed

The portfolio and risk sections use daily prices for a "sports and music
economy" basket; change --tickers to anything you like.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finmath import curve as C
from finmath import options as O
from finmath import portfolio as P
from finmath import rates as R
from finmath import risk as K

FIG = Path(__file__).resolve().parent.parent / "figures"

# ---- chart style (validated reference palette, light mode) ------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 2,
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.axisbelow": True,
})


def titled(fig, title, subtitle, gap=10):
    """Title and subtitle just above the top of the plot area, aligned to the figure's left edge."""
    from matplotlib.transforms import offset_copy
    top = max(a.get_position().y1 for a in fig.axes)
    fig.text(0.01, top, subtitle, fontsize=9.5, color=INK2, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=gap, units="points"))
    fig.text(0.01, top, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, y=gap + 17, units="points"))


def pct(ax, axis="y", decimals=0):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v * 100:.{decimals}f}%")
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(f)
    if decimals == 0:  # keep ticks on whole percentages so labels never round
        from matplotlib.ticker import MaxNLocator
        target.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  saved figures/{name}")


# ---- data ---------------------------------------------------------------------
def load_returns(tickers, market, years, offline):
    """Daily simple returns for the assets and the market index."""
    if not offline:
        try:
            import yfinance as yf

            px = yf.download(tickers + [market], period=f"{years}y", auto_adjust=True, progress=False)["Close"]
            px = px.dropna()
            if len(px) > 250:
                rets = px.pct_change().dropna()
                return rets[tickers].to_numpy(), rets[market].to_numpy(), tickers, market, "live"
        except Exception as exc:  # no internet, package missing, ticker renamed...
            print(f"  live download failed ({exc.__class__.__name__}); using synthetic data")
    # Synthetic: one-factor model with fat-tailed (Student t) shocks. Five years of
    # daily data cannot pin down average returns, so each series is shifted to hit
    # its intended mean exactly; volatilities and correlations stay random.
    rng = np.random.default_rng(42)
    n_days, n = 252 * years, len(tickers)
    mkt_mean = 0.10 / 252
    mkt = rng.normal(0, 0.011, n_days)
    mkt += mkt_mean - mkt.mean()
    betas = np.linspace(0.6, 1.5, n)
    alphas = np.linspace(0.01, 0.04, n) / 252
    idio = np.linspace(0.010, 0.022, n)
    noise = rng.standard_t(5, (n_days, n)) * idio * math.sqrt(3 / 5)
    noise -= noise.mean(axis=0)
    assets = alphas + np.outer(mkt - mkt_mean, betas) + betas * mkt_mean + noise
    names = [f"Synthetic {i + 1}" for i in range(n)]
    return assets, mkt, names, "Synthetic market", "synthetic"


# ---- 1. time value of money: two contract offers --------------------------------
def contract_offers():
    print("1. Contract offers (time value of money)")
    years = [1, 2, 3, 4]
    offer_a = [12, 11, 10, 9]    # front-loaded, 42m total
    offer_b = [9, 10, 11, 13]    # back-loaded, 43m total
    x = R.indifference_rate(offer_a, offer_b, years)
    rates = np.linspace(0, 0.20, 201)
    pv_a = [R.npv(offer_a, years, r) for r in rates]
    pv_b = [R.npv(offer_b, years, r) for r in rates]
    pv_x = R.npv(offer_a, years, x)
    print(f"   indifference rate {x:.2%}; PV of each offer there {pv_x:.2f}m")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(rates, pv_a, color=BLUE)
    ax.plot(rates, pv_b, color=ORANGE)
    ax.plot([x], [pv_x], "o", ms=7, color=INK, zorder=5)
    ax.annotate(f"Same value at {x:.1%}", (x, pv_x), xytext=(12, 10), textcoords="offset points", color=INK)
    ax.text(rates[-1], pv_a[-1], "  Offer A: 12, 11, 10, 9", color=INK, va="center")
    ax.text(rates[-1], pv_b[-1], "  Offer B: 9, 10, 11, 13", color=INK, va="center")
    ax.set_xlabel("Discount rate (player's opportunity cost of money)")
    ax.set_ylabel("Present value ($m)")
    pct(ax, "x")
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.02))
    ax.set_xlim(0, 0.20)
    titled(fig, "Which contract is worth more depends on the discount rate",
           "Two hypothetical four-year offers, salary paid at each year end ($m). "
           "B pays more in total, A pays sooner.")
    save(fig, "contract_offers.png")


# ---- 2. yield curve: bootstrapping ------------------------------------------------
def yield_curve():
    print("2. Yield curve (bootstrapping)")
    mats = [1, 2, 3, 5, 7, 10, 20, 30]
    pars = [0.0420, 0.0405, 0.0395, 0.0390, 0.0398, 0.0412, 0.0445, 0.0450]
    curve = C.bootstrap_from_par_rates(mats, pars)
    t = np.linspace(1, 30, 300)
    zero = curve.zero_rate(t)
    fwd_start = np.arange(0, 30)
    fwd = [curve.forward_rate(s, s + 1) for s in fwd_start]
    k10 = C.par_swap_rate(curve, 10)
    print(f"   10y par swap rate {k10:.4%}; zero 10y {curve.zero_rate(10):.4%}; "
          f"swap at 3.50% worth {C.swap_value(curve, 10e6, 0.035, 10):,.0f} per 10m to the fixed payer")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.stairs(fwd, np.arange(0, 31), color=ORANGE, lw=1.6, baseline=None)
    ax.plot(t, zero, color=BLUE)
    ax.plot(mats, pars, "o", ms=6.5, color=INK, zorder=5)
    ax.text(30.3, zero[-1], "Zero rate", color=INK, va="center")
    ax.text(30.3, fwd[-1] + 0.0006, "1-year forward", color=INK, va="center")
    ax.annotate("Par yield quotes (inputs)", (5, pars[3]), xytext=(4, -26), textcoords="offset points", color=INK)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Rate (annual compounding)")
    pct(ax, "y", 1)
    ax.set_xlim(0, 30)
    titled(fig, "Bootstrapped zero and forward curves from eight par yields",
           "Example quotes. Discount factors interpolated log-linearly (flat forwards between pillars), "
           "every input bond reprices exactly.")
    save(fig, "yield_curve.png")


# ---- 3. portfolio choice -----------------------------------------------------------
def portfolio(assets, mkt, names, market_name, source, rf):
    print("3. Portfolio choice and CAPM")
    mu_d, cov_d = P.estimate(assets)
    mu, cov = mu_d * 252, cov_d * 252
    vols = np.sqrt(np.diag(cov))
    w_gmv = P.gmv_weights(cov)
    r_gmv, v_gmv = P.portfolio_return(w_gmv, mu), P.portfolio_vol(w_gmv, cov)
    print(f"   GMV: return {r_gmv:.2%}, vol {v_gmv:.2%}")
    print("   GMV weights:  " + "  ".join(f"{n}: {w:+.0%}" for n, w in zip(names, w_gmv)))
    try:
        w_tan = P.tangency_weights(mu, cov, rf)
        r_tan, v_tan = P.portfolio_return(w_tan, mu), P.portfolio_vol(w_tan, cov)
        sharpe = P.sharpe_ratio(r_tan, v_tan, rf)
        print(f"   tangency: return {r_tan:.2%}, vol {v_tan:.2%}, Sharpe {sharpe:.2f}")
        print("   tangency weights:  " + "  ".join(f"{n}: {w:+.0%}" for n, w in zip(names, w_tan)))
    except ValueError as exc:
        w_tan = None
        print(f"   no tangency portfolio: {exc}")
    top = max(mu.max(), r_tan if w_tan is not None else 0) * 1.15
    rets, fvols = P.efficient_frontier(mu, cov, 300, max_return=top)
    print(f"   CAPM regressions vs {market_name} (daily excess returns):")
    rf_d = rf / 252
    for i, n in enumerate(names):
        res = P.single_index_regression(assets[:, i] - rf_d, mkt - rf_d)
        print(f"     {n:<14} beta {res.beta:5.2f}  alpha {res.alpha * 252:+6.2%}/yr  "
              f"t(alpha) {res.alpha_t_stat:+5.2f}  R2 {res.r_squared:4.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(fvols, rets, color=BLUE, label="Efficient frontier")
    ax.plot(vols, mu, "o", ms=6, color=REF, zorder=4)
    x_span = max(vols.max(), fvols.max())
    y_span = max(mu.max(), rets.max(), rf) - min(mu.min(), rets.min(), rf)
    for i, (n, v, m) in enumerate(zip(names, vols, mu)):
        # label on the right, unless another asset sits just to the right of this one
        crowded = any(0 < vols[j] - v < 0.12 * x_span and abs(mu[j] - m) < 0.04 * y_span
                      for j in range(len(names)) if j != i)
        ax.annotate(n, (v, m), xytext=(-6 if crowded else 6, -3), textcoords="offset points",
                    ha="right" if crowded else "left", color=INK2, fontsize=8.5)
    ax.plot([v_gmv], [r_gmv], "o", ms=7.5, color=INK, zorder=5)
    ax.annotate("Minimum\nvariance", (v_gmv, r_gmv), xytext=(-8, -6), textcoords="offset points",
                ha="right", va="top", color=INK)
    if w_tan is not None:
        cal_v = np.linspace(0, max(fvols.max(), v_tan) * 1.05, 50)
        ax.plot(cal_v, rf + sharpe * cal_v, color=ORANGE, label="Capital allocation line")
        ax.plot([v_tan], [r_tan], "o", ms=7.5, color=INK, zorder=5)
        ax.annotate(f"Tangency (Sharpe {sharpe:.2f})", (v_tan, r_tan), xytext=(-8, 10), textcoords="offset points",
                    ha="right", color=INK)
    else:
        ax.axhline(rf, color=REF, lw=1.2, ls=(0, (4, 3)))
        ax.text(0.002, rf, f" Risk-free {rf:.1%}", color=INK2, va="bottom", fontsize=8.5)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    ax.set_xlabel("Volatility (annualised)")
    ax.set_ylabel("Expected return (annualised)")
    pct(ax, "x")
    pct(ax, "y")
    ax.set_xlim(0, None)
    label = "daily prices, last 5 years" if source == "live" else "SYNTHETIC returns (run without --offline for live prices)"
    note = (f"Short positions allowed, risk-free rate {rf:.1%}." if w_tan is not None else
            f"Short positions allowed. The risk-free rate ({rf:.1%}) is above the minimum-variance "
            "return, so no tangency portfolio exists.")
    titled(fig, "Efficient frontier and the best risky portfolio", f"{len(names)} assets, {label}. {note}")
    save(fig, "efficient_frontier.png")
    return mu_d, cov_d


# ---- 4. binomial tree converging to Black-Scholes --------------------------------
def binomial_convergence():
    print("4. Binomial tree vs Black-Scholes")
    S, Kp, T, r, v = 100, 100, 1, 0.05, 0.2
    bs = float(O.black_scholes(S, Kp, T, r, v))
    steps = np.arange(1, 201)
    tree = [O.binomial_price(S, Kp, T, int(n), r=r, sigma=v).price for n in steps]
    am_put = O.binomial_price(S, Kp, T, 1000, r=r, sigma=v, kind="put", american=True).price
    eu_put = float(O.black_scholes(S, Kp, T, r, v, "put"))
    print(f"   Black-Scholes call {bs:.4f}; tree with 200 steps {tree[-1]:.4f}; "
          f"early-exercise premium on the put {am_put - eu_put:.4f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(bs, color=REF, lw=1.2, ls=(0, (4, 3)))
    ax.plot(steps, tree, color=BLUE, lw=1.4)
    ax.text(200, bs + 0.12, f"Black-Scholes {bs:.2f}", ha="right", color=INK2)
    ax.annotate(f"1 step: {tree[0]:.2f}", (1, tree[0]), xytext=(8, 0), textcoords="offset points", color=INK, va="center")
    ax.set_xlabel("Number of steps in the tree")
    ax.set_ylabel("Call price")
    ax.set_xlim(0, 200)
    titled(fig, "A binomial tree converges to the Black-Scholes price",
           "At-the-money call: spot 100, strike 100, one year, rate 5%, volatility 20%. "
           "Tree calibrated with u = exp(vol x sqrt(dt)).")
    save(fig, "binomial_convergence.png")


# ---- 5. delta hedging -----------------------------------------------------------
def delta_hedging():
    print("5. Delta hedging")
    S, Kp, T, r, v = 100, 100, 0.25, 0.03, 0.2
    premium = float(O.black_scholes(S, Kp, T, r, v))
    ns = np.array([4, 8, 16, 32, 64, 128, 256])
    spread = []
    for n in ns:
        pnl = O.simulate_delta_hedge(S, Kp, T, r, v, int(n), n_paths=5000, mu=0.10, seed=1)
        spread.append(pnl.std() / premium)
        print(f"   {n:>3} rebalances: mean P&L {pnl.mean():+.3f}, spread {pnl.std():.3f} ({pnl.std() / premium:.1%} of premium)")
    spread = np.array(spread)
    theory = spread[0] * np.sqrt(ns[0] / ns)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ns, theory, color=REF, lw=1.2, ls=(0, (4, 3)))
    ax.plot(ns, spread, "o-", color=BLUE, ms=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.text(ns[-1] * 1.08, theory[-1], "1 / sqrt(n)\nreference", color=INK2, va="center", fontsize=9)
    ax.annotate(f"{spread[0]:.0%}", (ns[0], spread[0]), xytext=(8, 0), textcoords="offset points", color=INK, va="center")
    ax.annotate(f"{spread[-1]:.1%}", (ns[-1], spread[-1]), xytext=(0, 10), textcoords="offset points",
                color=INK, ha="center")
    ax.set_xlabel("Number of times the hedge is rebalanced over 3 months")
    ax.set_ylabel("Spread of hedged P&L (% of premium)")
    pct(ax, "y")
    ax.set_ylim(0, None)
    titled(fig, "Rebalancing a delta hedge more often shrinks the risk",
           "Sold one at-the-money call and hedged with shares; 5,000 simulated paths each. "
           "Real-world drift 10% does not matter.")
    save(fig, "delta_hedging.png")


# ---- 6. option strategies ---------------------------------------------------------
def strategies():
    print("6. Option strategies")
    S0, T, r, v = 100, 0.25, 0.03, 0.25
    put90 = float(O.black_scholes(S0, 90, T, r, v, "put"))
    call110 = float(O.black_scholes(S0, 110, T, r, v))
    carry = math.exp(r * T)
    S = np.linspace(60, 140, 321)
    panels = [
        ("Protective put", "Stock + put at 90", O.protective_put(S0, 90, put90)),
        ("Covered call", "Stock - call at 110", O.covered_call(S0, 110, call110)),
        ("Collar", "Stock + put 90 - call 110", O.collar(S0, 90, put90, 110, call110)),
    ]
    stock_only = S - S0 * carry
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, (name, desc, legs) in zip(axes, panels):
        prof = O.strategy_profit(S, legs, carry)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.plot(S, stock_only, color=REF, lw=1.2, ls=(0, (4, 3)))
        ax.plot(S, prof, color=BLUE)
        ax.text(0, 1.10, name, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK)
        ax.text(0, 1.03, desc, transform=ax.transAxes, fontsize=8.5, color=INK2)
        ax.set_xlabel("Stock price at expiry")
        print(f"   {name:<15} worst {prof.min():+.2f}, best (in range) {prof.max():+.2f}")
    axes[0].set_ylabel("Profit at expiry")
    axes[1].annotate("Stock only", (130, 130 - S0 * carry), xytext=(-6, 4), textcoords="offset points",
                     ha="right", va="bottom", color=INK2, fontsize=8.5)
    titled(fig, "Three ways to protect a stock position with options",
           f"Spot 100, 3 months, rate 3%, volatility 25%. Premiums from Black-Scholes "
           f"(put 90: {put90:.2f}, call 110: {call110:.2f}), grown to expiry.", gap=38)
    save(fig, "option_strategies.png")


# ---- 7. Value at Risk and Expected Shortfall ------------------------------------
def value_at_risk(assets, source):
    print("7. Value at Risk and Expected Shortfall")
    w = np.full(assets.shape[1], 1 / assets.shape[1])
    port = assets @ w
    out = {}
    for a in (0.95, 0.99):
        out[a] = dict(
            hist_var=K.var_historical(port, a), hist_es=K.es_historical(port, a),
            norm_var=K.var_normal(port.mean(), port.std(ddof=1), a),
            norm_es=K.es_normal(port.mean(), port.std(ddof=1), a),
        )
        o = out[a]
        print(f"   {a:.0%}: historical VaR {o['hist_var']:.2%}, ES {o['hist_es']:.2%} | "
              f"normal VaR {o['norm_var']:.2%}, ES {o['norm_es']:.2%}")
    for method in ("historical", "normal"):
        _, _, kt = K.rolling_var_backtest(port, window=250, alpha=0.99, method=method)
        verdict = "rejected" if kt.reject else "not rejected"
        print(f"   backtest 99% {method:<10}: {kt.exceptions} breaches vs {kt.expected:.1f} expected, "
              f"Kupiec p = {kt.p_value:.3f} ({verdict})")

    v99, e99 = out[0.99]["hist_var"], out[0.99]["hist_es"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(port, bins=90, color=BLUE, edgecolor="white", linewidth=0.6)
    ymax = ax.get_ylim()[1]
    ax.axvline(-v99, color=ORANGE, lw=2)
    ax.axvline(-e99, color=AQUA, lw=2)
    ax.text(-v99, ymax * 0.92, f" 99% VaR\n loss {v99:.1%}", color=INK, va="top")
    ax.text(-e99, ymax * 0.62, f"99% ES \nloss {e99:.1%} ", color=INK, va="top", ha="right")
    ax.set_xlabel("Daily return of an equal-weight portfolio")
    ax.set_ylabel("Number of days")
    pct(ax, "x")
    ax.grid(axis="x", visible=False)
    label = "historical daily returns" if source == "live" else "SYNTHETIC daily returns"
    titled(fig, "Value at Risk marks the cut-off; Expected Shortfall averages beyond it",
           f"Equal-weight portfolio of the same assets, {label}.")
    save(fig, "var_es.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=["NKE", "MANU", "MSGS", "DKNG", "SPOT", "LYV"])
    ap.add_argument("--market", default="SPY")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate")
    ap.add_argument("--offline", action="store_true", help="use synthetic returns")
    args = ap.parse_args()

    contract_offers()
    yield_curve()
    assets, mkt, names, market_name, source = load_returns(args.tickers, args.market, args.years, args.offline)
    portfolio(assets, mkt, names, market_name, source, args.rf)
    binomial_convergence()
    delta_hedging()
    strategies()
    value_at_risk(assets, source)


if __name__ == "__main__":
    main()
