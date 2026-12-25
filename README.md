# finmath-lab

**Financial mathematics from first principles, in Python.** Interest rates, yield curves,
portfolio theory, derivatives pricing and market risk. Each formula is written from scratch
in NumPy and tested against textbook numbers and no-arbitrage identities.

Built by Omar (Data & Business Analytics, IE University) alongside the Financial Mathematics course,
to turn what I learned on paper into working, tested code.

![Efficient frontier](figures/efficient_frontier.png)

---

## What it does

| Area | Module | What you can do | How it is checked |
|---|---|---|---|
| **Rates & time value** | `rates` | Convert between compounding conventions (EAR, continuous), price cash flows, find IRR and the *indifference rate* between two payment plans | IRR sets NPV to zero; continuous = limit of frequent compounding |
| **Bonds** | `rates` | Price from yield, solve yield to maturity, Macaulay/modified duration, DV01, convexity | Bond at par when yield = coupon; duration predicts small price moves |
| **Yield curve** | `curve` | Bootstrap discount factors from coupon bonds or par yields (handles gaps like 5y → 7y), read zero and forward rates, price any cash flows off the curve | Every input bond reprices exactly; forward rates link zero rates |
| **Swaps & FRAs** | `curve` | Par swap rate, value of a payer/receiver swap, swap DV01, FRA value, day counts | New swap at par rate is worth 0; FRA at the forward rate is worth 0 |
| **Forwards & futures** | `forwards` | Forward prices with dividends, storage, foreign rates (covered interest parity); value of an existing forward; detect cash-and-carry arbitrage; simulate a futures margin account | New forward is worth 0; margin calls top back up to initial margin |
| **Portfolio theory** | `portfolio` | Mean/covariance, global minimum variance, efficient frontier (closed form), tangency portfolio, capital allocation line | GMV beats 2,000 random portfolios; tangency has the highest Sharpe; two-asset formula = matrix formula |
| **CAPM & performance** | `portfolio` | Single-index regression (alpha, beta, R², t-stat), Sharpe, Treynor, Jensen's alpha, information ratio | Regression beta = cov / var |
| **Options** | `options` | Payoffs and strategies (protective put, covered call, collar), put-call parity and its arbitrage, one-period replication, risk-neutral probabilities, binomial trees (European and American), Black-Scholes and Greeks, delta-hedging simulation | Hull's textbook examples reproduce (4.76 / 0.81, 0.633, 4.1923 / 5.0894); tree converges to Black-Scholes; tree Greeks match analytic Greeks |
| **Market risk** | `risk` | VaR and Expected Shortfall: discrete distributions (with the boundary split), normal and historical; rolling backtest with the Kupiec test | Shows VaR is not subadditive and ES is; historical → normal on large samples |

**57 tests**, run on every push by GitHub Actions.

## Results

**Time value of money: two contract offers.** A front-loaded offer beats a bigger back-loaded one once the
player's discount rate passes the indifference rate.

![Contract offers](figures/contract_offers.png)

**Bootstrapping.** Eight par yields become a full discount curve; the forward curve shows what the market
implies for each future year.

![Yield curve](figures/yield_curve.png)

**Binomial tree → Black-Scholes.** The tree price oscillates and converges as the number of steps grows.

![Binomial convergence](figures/binomial_convergence.png)

**Delta hedging.** Selling a call and hedging it with shares: more frequent rebalancing shrinks the risk
roughly like 1/√n, whatever the stock's real-world drift.

![Delta hedging](figures/delta_hedging.png)

**Option strategies.** Profit at expiry with premiums priced by Black-Scholes.

![Option strategies](figures/option_strategies.png)

**Value at Risk and Expected Shortfall** for an equal-weight portfolio of the same assets.

![VaR and ES](figures/var_es.png)

## Quick start

```bash
git clone https://github.com/Omarkh56/finmath-lab.git
cd finmath-lab
pip install -e ".[demo,dev]"

pytest                       # run the 57 tests
python examples/demo.py      # rebuild every chart (live prices from Yahoo Finance)
python examples/demo.py --offline   # same, with synthetic returns
```

The portfolio and risk charts default to a "sports and music economy" basket
(Nike, Manchester United, Madison Square Garden Sports, DraftKings, Spotify, Live Nation; S&P 500 ETF as the market).
Change it with `--tickers AAPL MSFT ... --market SPY`.

## Examples

```python
import math
from finmath import curve, options, portfolio, rates, risk

# Bootstrap a curve from par yields and value a 10-year swap
c = curve.bootstrap_from_par_rates([1, 2, 3, 5, 7, 10], [0.042, 0.0405, 0.0395, 0.039, 0.0398, 0.0412])
k = curve.par_swap_rate(c, 10)                       # fair fixed rate
v = curve.swap_value(c, 10_000_000, 0.035, 10)       # pay 3.5% fixed on 10m
print(f"10y par swap rate {k:.3%}, value to the fixed payer {v:,.0f}")

# American put on a binomial tree vs the European price
am = options.binomial_price(100, 110, 1, 500, r=0.08, sigma=0.2, kind="put", american=True)
eu = options.black_scholes(100, 110, 1, 0.08, 0.2, kind="put")
print(f"early-exercise premium {am.price - eu:.3f}, tree delta {am.delta:.3f}")

# Indifference rate between two salary plans
print(f"{rates.indifference_rate([12, 11, 10, 9], [9, 10, 11, 13], [1, 2, 3, 4]):.2%}")

# Expected Shortfall from a discrete loss table
print(f"{risk.es_discrete([10, 0, -20, -50], [0.90, 0.06, 0.03, 0.01], alpha=0.95):.2f}")   # 22.00
```

## Design choices

- **Discount factors are the core object.** Zero rates, forward rates, par rates, swap and FRA values are all
  read off `D(0, t)`, so the compounding convention never gets mixed up.
- **Few dependencies.** NumPy only for the library. Yields and IRRs use a bisection root-finder written here
  (it never jumps outside the valid range like Newton's method can); the normal distribution comes from the
  standard library.
- **Two methods check each other.** The binomial tree and Black-Scholes are independent implementations;
  the tests require them to agree.
- **Fails loudly instead of returning nonsense.** A tree with `d < R < u` broken (arbitrage), a bond quote
  that implies a negative discount factor, or a risk-free rate above the minimum-variance return (no tangency
  portfolio exists) all raise errors with a plain explanation.

## Roadmap

- Long-only efficient frontier with `scipy.optimize` (the closed form allows short selling)
- Monte Carlo option pricer with antithetic variates, compared with the tree
- Pull today's US Treasury par yields and bootstrap the real curve
- Interactive Streamlit dashboard for the contract, curve and option tools

## Project layout

```
finmath/
  rates.py      rate conventions, time value of money, bonds, duration
  curve.py      discount curves, bootstrapping, forward rates, FRAs, swaps
  forwards.py   forward prices, currency forwards, arbitrage, futures margin
  portfolio.py  return and risk, frontier, CAPM, performance measures
  options.py    payoffs, parity, binomial trees, Black-Scholes, hedging
  risk.py       VaR, Expected Shortfall, backtesting
tests/          one test file per module
examples/demo.py   builds every chart in figures/
```
