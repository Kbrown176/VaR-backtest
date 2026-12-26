import numpy as np
import pandas as pd
import pytest

from var_backtest.historical import historical_var
from var_backtest.parametric import ewma_var, normal_var
from var_backtest.rolling import rolling_forecast, violations


def make_returns(n, seed=0):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(np.random.default_rng(seed).normal(scale=0.01, size=n), index=dates)


def test_forecasts_cover_every_day_after_the_first_window():
    returns = make_returns(300)
    var = rolling_forecast(returns, normal_var, window=250)
    assert var.index.equals(returns.index[250:])


def test_each_forecast_uses_exactly_the_preceding_window():
    returns = make_returns(300)
    var = rolling_forecast(returns, normal_var, window=250, level=0.95)
    assert var.iloc[0] == normal_var(returns.iloc[:250], 0.95)
    assert var.iloc[-1] == normal_var(returns.iloc[49:299], 0.95)


@pytest.mark.parametrize("model", [historical_var, normal_var, ewma_var])
def test_no_look_ahead(model):
    # A crash on day t must leave every forecast up to and including day t
    # unchanged, and must raise the forecast for the day after
    returns = make_returns(300)
    crashed = returns.copy()
    crashed.iloc[280] = -0.50
    before = rolling_forecast(returns, model, window=250)
    after = rolling_forecast(crashed, model, window=250)
    crash_day = returns.index[280]
    pd.testing.assert_series_equal(before.loc[:crash_day], after.loc[:crash_day])
    assert after.iloc[31] > before.iloc[31]


def test_parameters_are_refitted_on_schedule_from_past_data_only():
    returns = make_returns(300)
    windows = []

    def fit(history):
        windows.append(history)
        return len(windows)

    def model(history, level, params):
        return params

    forecast = rolling_forecast(returns, model, window=250, fit=fit, refit_every=20)
    # 50 forecasts: refitted before the 1st, 21st and 41st
    assert forecast.tolist() == [1] * 20 + [2] * 20 + [3] * 10
    for start, history in zip([0, 20, 40], windows, strict=True):
        assert np.array_equal(history, returns.iloc[start : start + 250])


def test_violations_are_losses_strictly_beyond_var():
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    returns = pd.Series([-0.03, -0.02, -0.01, 0.05], index=dates)
    var = pd.Series(0.02, index=dates)
    assert violations(returns, var).tolist() == [True, False, False, False]


def test_correct_model_violates_at_the_stated_rate():
    returns = make_returns(20_000, seed=1)
    var = rolling_forecast(returns, normal_var, window=500, level=0.95)
    hits = violations(returns, var)
    standard_error = np.sqrt(0.05 * 0.95 / len(hits))
    assert abs(hits.mean() - 0.05) < 4 * standard_error


@pytest.mark.parametrize("window", [0, 300, 301])
def test_bad_window_raises(window):
    with pytest.raises(ValueError):
        rolling_forecast(make_returns(300), normal_var, window=window)


def test_missing_returns_raise():
    returns = make_returns(300)
    returns.iloc[5] = np.nan
    with pytest.raises(ValueError):
        rolling_forecast(returns, normal_var, window=250)
