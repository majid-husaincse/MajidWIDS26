"""
WiDS 6.0 — Quant Trading: Week 1 toolkit.

Complete every function marked TODO. Then run:

    python toolkit.py

and make sure every check prints PASS. Do not change function names or signatures:
you'll import this file in later weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Returns & risk
# ---------------------------------------------------------------------------

def log_returns(prices: pd.Series) -> pd.Series:
    """Log returns ln(P_t / P_{t-1}). Drop the first (NaN) value."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def annualised_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Standard deviation of returns, scaled by sqrt(periods_per_year)."""
    return float(returns.std() * np.sqrt(periods_per_year))   # sample std (ddof=1)


def sharpe(returns: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> float:
    """Annualised Sharpe ratio. `rf` is the risk-free rate PER PERIOD."""
    excess = returns - rf
    sd = excess.std()
    if not sd > 0:                       # flat or too-short series: ratio is undefined
        return np.nan
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised mean return divided by annualised downside deviation.

    Downside deviation = sqrt(mean(min(r, 0)^2)) over ALL periods (not just negative ones).
    """
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    if not downside > 0:                 # no losing period: ratio is undefined
        return np.nan
    # (mean * N) / (downside * sqrt(N)) = mean / downside * sqrt(N)
    return float(returns.mean() / downside * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the compounded equity curve (1 + r).cumprod().

    Return a NEGATIVE number, e.g. -0.25 for a 25% drawdown.
    """
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


# ---------------------------------------------------------------------------
# Order book
# ---------------------------------------------------------------------------

def book_features(bids: pd.DataFrame, asks: pd.DataFrame) -> dict:
    """Top-of-book features.

    `bids` and `asks` have columns ['price', 'qty'], sorted best first
    (bids descending by price, asks ascending).

    Return a dict with keys:
        'spread', 'mid', 'spread_bps', 'imbalance', 'microprice'
    using ONLY the best level of each side:
        imbalance  = (Vb - Va) / (Vb + Va)
        microprice = (ask * Vb + bid * Va) / (Vb + Va)
    """
    bid, ask = float(bids["price"].iloc[0]), float(asks["price"].iloc[0])
    vb, va = float(bids["qty"].iloc[0]), float(asks["qty"].iloc[0])
    mid = (bid + ask) / 2
    return {
        "spread": ask - bid,
        "mid": mid,
        "spread_bps": (ask - bid) / mid * 1e4,
        "imbalance": (vb - va) / (vb + va),
        # each price is weighted by the size on the OTHER side
        "microprice": (ask * vb + bid * va) / (vb + va),
    }


def market_order_avg_price(book_side: pd.DataFrame, qty: float) -> float:
    """Average fill price of a market order for `qty` units that walks `book_side`
    (pass asks for a buy, bids for a sell). Return np.nan if the book is too thin."""
    if qty <= 0:
        raise ValueError("qty must be positive")
    price = book_side["price"].to_numpy(dtype=float)
    size = book_side["qty"].to_numpy(dtype=float)
    if size.sum() < qty:
        return np.nan
    filled_before = np.cumsum(size) - size                  # units filled at better levels
    take = np.clip(qty - filled_before, 0.0, size)          # units taken from each level
    return float((take * price).sum() / qty)


# ---------------------------------------------------------------------------
# Self-checks: don't edit below this line
# ---------------------------------------------------------------------------

def _check(name, got, expected, tol=1e-6):
    ok = (np.isnan(expected) and np.isnan(got)) or abs(got - expected) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got!r}, expected {expected!r}")
    return ok


def _run_checks():
    results = []
    px = pd.Series([100.0, 110.0, 99.0, 108.9])
    lr = log_returns(px)
    results.append(_check("log_returns length", len(lr), 3))
    results.append(_check("log_returns sum", lr.sum(), np.log(108.9 / 100)))

    r = pd.Series([0.01, -0.02, 0.015, 0.0, -0.005, 0.02])
    results.append(_check("annualised_vol", annualised_vol(r), r.std() * np.sqrt(252)))
    results.append(_check("sharpe", sharpe(r), r.mean() / r.std() * np.sqrt(252)))
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    results.append(_check("sortino", sortino(r), r.mean() * 252 / (dd * np.sqrt(252))))
    results.append(_check("max_drawdown", max_drawdown(pd.Series([0.1, -0.5, 0.2])), -0.5))
    results.append(_check("max_drawdown (two dips)", max_drawdown(pd.Series([0.1, -0.1, 0.0, 0.2, -0.3])), -0.3))

    bids = pd.DataFrame({"price": [250.10, 250.00], "qty": [40.0, 100.0]})
    asks = pd.DataFrame({"price": [250.30, 250.40], "qty": [10.0, 50.0]})
    f = book_features(bids, asks)
    results.append(_check("spread", f["spread"], 0.20))
    results.append(_check("mid", f["mid"], 250.20))
    results.append(_check("spread_bps", f["spread_bps"], 0.20 / 250.20 * 1e4))
    results.append(_check("imbalance", f["imbalance"], 0.6))
    results.append(_check("microprice", f["microprice"], 250.26))

    asks2 = pd.DataFrame({"price": [100.02, 100.03, 100.04], "qty": [80.0, 150.0, 300.0]})
    results.append(_check("market buy 200", market_order_avg_price(asks2, 200), 100.026))
    results.append(_check("market buy 50", market_order_avg_price(asks2, 50), 100.02))
    results.append(_check("market buy too big", market_order_avg_price(asks2, 10_000), np.nan))

    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    try:
        _run_checks()
    except NotImplementedError:
        import traceback
        fn = traceback.extract_tb(__import__("sys").exc_info()[2])[-1].name
        print(f"\nNot done yet: `{fn}` still raises NotImplementedError. Fill in the TODOs and re-run.")
