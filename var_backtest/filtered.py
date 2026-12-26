import numpy as np

from var_backtest.garch import fit_garch, garch_variance
from var_backtest.historical import historical_es, historical_var


def filtered_returns(returns, params=None):
    """Past returns rescaled to the volatility forecast for the next day.

    Each return is divided by its own GARCH volatility, which leaves shocks of
    comparable size, then multiplied by tomorrow's. A 1% loss on a calm day
    counts as a much larger loss if tomorrow is forecast to be turbulent.
    """
    returns = np.asarray(returns, dtype=float)
    if params is None:
        params = fit_garch(returns)
    volatility = np.sqrt(garch_variance(returns, params))
    return returns / volatility[:-1] * volatility[-1]


def filtered_historical_var(returns, level=0.99, params=None):
    """One-day VaR from filtered historical simulation.

    Combines the two ideas the other models use separately: GARCH tracks
    changes in volatility, and the shape of the tail comes from the data
    rather than from an assumed distribution (Barone-Adesi et al., 1999).
    GARCH parameters are estimated from the returns if not given.
    """
    return historical_var(filtered_returns(returns, params), level)


def filtered_historical_es(returns, level=0.99, params=None):
    """One-day Expected Shortfall from filtered historical simulation."""
    return historical_es(filtered_returns(returns, params), level)
