import numpy as np
from scipy.stats import norm


def normal_var(returns, level=0.99):
    """One-day VaR assuming returns are independent draws from one normal.

    Uses the sample mean and standard deviation, and is reported as a
    positive loss. Every day in the window counts equally, so the estimate
    is slow to react when volatility changes.
    """
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2:
        raise ValueError("At least two returns are needed to estimate volatility")
    return float(norm.ppf(level) * returns.std(ddof=1) - returns.mean())


def ewma_volatility(returns, decay=0.94):
    """Volatility forecast for the next day, weighting recent returns most.

    The RiskMetrics estimator: each squared return counts for decay times as
    much as the one after it. The weights are rescaled to sum to 1 because
    the window is finite. The mean is taken as zero, since a daily mean is
    tiny next to daily volatility and is estimated poorly.
    """
    if not 0 < decay < 1:
        raise ValueError("decay must be between 0 and 1")
    returns = np.asarray(returns, dtype=float)
    if len(returns) == 0:
        raise ValueError("At least one return is needed to estimate volatility")
    weights = decay ** np.arange(len(returns) - 1, -1, -1)
    return float(np.sqrt(np.average(returns**2, weights=weights)))


def ewma_var(returns, level=0.99, decay=0.94):
    """One-day VaR from a zero-mean normal with EWMA volatility."""
    return float(norm.ppf(level) * ewma_volatility(returns, decay))
