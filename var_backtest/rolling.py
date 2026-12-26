import numpy as np
import pandas as pd


def rolling_forecast(returns, model, window=500, level=0.99, fit=None, refit_every=21):
    """Out-of-sample one-day risk forecasts from a rolling window.

    The forecast labelled with day t is made at the close of day t - 1, from
    the window returns before t and nothing later. model is any function
    taking (returns, level) and returning a positive loss.

    A model whose parameters are slow to estimate can supply fit, a function
    from a window of returns to parameters. They are then re-estimated every
    refit_every days (21 is about a month) and passed to model as a third
    argument, while the window of returns itself still moves every day.
    """
    if not 0 < window < len(returns):
        raise ValueError(f"window must be between 1 and {len(returns) - 1}")
    values = returns.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("returns contain missing values")

    forecasts = []
    for i in range(len(values) - window):
        history = values[i : i + window]
        if fit is None:
            forecasts.append(model(history, level))
        else:
            if i % refit_every == 0:
                params = fit(history)
            forecasts.append(model(history, level, params))
    return pd.Series(forecasts, index=returns.index[window:], name="forecast")


def violations(returns, var):
    """True on each forecast day whose loss was larger than the VaR forecast."""
    return (returns.loc[var.index] < -var).rename("violation")
