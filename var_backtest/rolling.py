import numpy as np
import pandas as pd


def rolling_var(returns, model, window=500, level=0.99):
    """Out-of-sample one-day VaR forecasts from a rolling window.

    The forecast labelled with day t is made at the close of day t - 1, from
    the window returns before t and nothing later. model is any function
    taking (returns, level) and returning VaR as a positive loss.
    """
    if not 0 < window < len(returns):
        raise ValueError(f"window must be between 1 and {len(returns) - 1}")
    values = returns.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("returns contain missing values")
    forecasts = [model(values[t - window : t], level) for t in range(window, len(values))]
    return pd.Series(forecasts, index=returns.index[window:], name="VaR")


def violations(returns, var):
    """True on each forecast day whose loss was larger than the VaR forecast."""
    return (returns.loc[var.index] < -var).rename("violation")
