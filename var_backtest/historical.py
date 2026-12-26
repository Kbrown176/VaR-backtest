import numpy as np


def historical_var(returns, level=0.99):
    """One-day VaR read off the empirical distribution of past returns.

    VaR is reported as a positive loss: 0.02 means a 2% loss is exceeded
    with probability 1 - level.

    The quantile sits at position level * (n + 1) in the sorted losses. For
    independent draws from any continuous distribution, the next loss then
    exceeds it with probability exactly 1 - level (when that position is a
    whole number). NumPy's default rule sits slightly further in, which
    would build a small excess of violations into the backtest.
    """
    losses = -np.asarray(returns, dtype=float)
    n = len(losses)
    if (n + 1) * (1 - level) < 1 - 1e-9:
        raise ValueError(f"{n} returns are too few to estimate a {level:.1%} quantile")
    return float(np.quantile(losses, level, method="weibull"))


def historical_es(returns, level=0.99):
    """One-day Expected Shortfall: the average of the worst past losses.

    VaR says how often a loss is exceeded, ES how bad it is on average when it
    is. With 500 returns and a 99% level this averages the worst 5 losses.
    When the tail is not a whole number of days, the last one counts in part.
    """
    losses = np.sort(-np.asarray(returns, dtype=float))[::-1]
    # Same requirement as VaR, so that both exist for the same windows
    if (len(losses) + 1) * (1 - level) < 1 - 1e-9:
        raise ValueError(f"{len(losses)} returns are too few to estimate a {level:.1%} tail")
    tail_days = len(losses) * (1 - level)
    # Weight 1 for each full day in the tail, a fraction for the last, 0 after
    weights = np.clip(tail_days - np.arange(len(losses)), 0, 1)
    return float(np.average(losses, weights=weights))
