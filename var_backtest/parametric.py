import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm
from scipy.stats import t as student_t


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


def normal_es(returns, level=0.99):
    """One-day Expected Shortfall under the same assumptions as normal_var."""
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2:
        raise ValueError("At least two returns are needed to estimate volatility")
    return float(_normal_tail_mean(level) * returns.std(ddof=1) - returns.mean())


def _normal_tail_mean(level):
    # Average of a standard normal over its worst 1 - level of outcomes
    return norm.pdf(norm.ppf(level)) / (1 - level)


def fit_degrees_of_freedom(returns):
    """Degrees of freedom of a Student-t matched to the returns' mean and variance.

    The returns are standardised with their sample mean and standard
    deviation, then the degrees of freedom maximise the likelihood of a
    Student-t scaled to unit variance. Few degrees of freedom mean fat tails;
    200, the upper limit, is indistinguishable from a normal here.
    """
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2:
        raise ValueError("At least two returns are needed to fit a Student-t")
    squared = ((returns - returns.mean()) / returns.std(ddof=1)) ** 2

    def negative_log_likelihood(inverse_df):
        df = 1 / inverse_df
        constant = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(np.pi * (df - 2))
        return -np.sum(constant - (df + 1) / 2 * np.log1p(squared / (df - 2)))

    # Searching over 1/df spreads the range evenly between fat and thin tails.
    # The variance only exists above 2 degrees of freedom.
    bounds = (1 / 200, 1 / 2.05)
    return float(1 / minimize_scalar(negative_log_likelihood, bounds=bounds, method="bounded").x)


def student_t_var(returns, level=0.99, df=None):
    """One-day VaR assuming returns are independent draws from one Student-t.

    Has the same mean and volatility as normal_var, so the two differ only
    in the shape of the tail. df is estimated from the returns if not given.
    """
    returns = np.asarray(returns, dtype=float)
    if df is None:
        df = fit_degrees_of_freedom(returns)
    # A standard Student-t has variance df / (df - 2), so rescale it to 1
    scale = returns.std(ddof=1) * np.sqrt((df - 2) / df)
    return float(student_t.ppf(level, df) * scale - returns.mean())


def student_t_es(returns, level=0.99, df=None):
    """One-day Expected Shortfall under the same assumptions as student_t_var."""
    returns = np.asarray(returns, dtype=float)
    if df is None:
        df = fit_degrees_of_freedom(returns)
    quantile = student_t.ppf(level, df)
    tail_mean = student_t.pdf(quantile, df) / (1 - level) * (df + quantile**2) / (df - 1)
    scale = returns.std(ddof=1) * np.sqrt((df - 2) / df)
    return float(tail_mean * scale - returns.mean())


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


def ewma_es(returns, level=0.99, decay=0.94):
    """One-day Expected Shortfall under the same assumptions as ewma_var."""
    return float(_normal_tail_mean(level) * ewma_volatility(returns, decay))
