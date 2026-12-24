from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(tickers, start, end, cache_dir="data"):
    """Dividend-adjusted daily closes, one column per ticker.

    Prices are downloaded from Yahoo Finance once and then read from a CSV
    cache, so repeated runs use identical data. Only dates on which every
    ticker traded are kept. As with yfinance, the end date is not included.
    """
    tickers = list(tickers)
    path = Path(cache_dir) / f"{'-'.join(tickers)}_{start}_{end}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    prices = _download(tickers, start, end)
    missing = [t for t in tickers if t not in prices or prices[t].isna().all()]
    if missing:
        raise ValueError(f"No price data returned for: {', '.join(missing)}")

    prices = prices[tickers].dropna()
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices


def _download(tickers, start, end):
    # Imported here so the models and tests do not need yfinance or a network
    import yfinance as yf

    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    return data["Close"]


def simple_returns(prices):
    """Daily simple returns, P_t / P_(t-1) - 1.

    Simple returns are used rather than log returns because a portfolio's
    simple return is exactly the weighted average of its assets' returns.
    """
    return prices.pct_change(fill_method=None).iloc[1:]


def portfolio_returns(returns, weights):
    """Daily returns of a portfolio rebalanced to fixed weights every day.

    weights maps each ticker to its share of the portfolio and must sum to 1.
    """
    weights = pd.Series(weights, dtype=float)
    if set(weights.index) != set(returns.columns):
        raise ValueError("weights and returns must cover the same tickers")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"weights must sum to 1, got {weights.sum():.4f}")
    return returns[weights.index].dot(weights).rename("portfolio")
