import numpy as np
import pandas as pd
import pytest

from var_backtest.filtered import filtered_historical_var, filtered_returns
from var_backtest.garch import GarchParams, fit_garch, garch_variance
from var_backtest.historical import historical_var
from var_backtest.rolling import rolling_forecast

PARAMS = GarchParams(omega=2e-6, alpha=0.08, beta=0.90)


def test_constant_volatility_reduces_to_historical_simulation():
    returns = np.random.default_rng(0).normal(scale=0.01, size=500)
    constant = GarchParams(np.mean(returns**2), 0, 0)
    assert np.allclose(filtered_returns(returns, constant), returns)
    assert filtered_historical_var(returns, 0.99, constant) == pytest.approx(historical_var(returns))


def test_rescaling_matches_the_definition():
    returns = np.random.default_rng(1).normal(scale=0.01, size=50)
    volatility = np.sqrt(garch_variance(returns, PARAMS))
    shock = returns[10] / volatility[10]
    assert filtered_returns(returns, PARAMS)[10] == pytest.approx(shock * volatility[50])


def test_var_rises_after_turbulence_when_historical_var_cannot():
    # The same returns in a different order: historical simulation gives the
    # same answer, filtered historical simulation should not
    rng = np.random.default_rng(2)
    calm, turbulent = rng.normal(scale=0.005, size=450), rng.normal(scale=0.02, size=50)
    calm_now, turbulent_now = np.r_[turbulent, calm], np.r_[calm, turbulent]
    assert historical_var(calm_now) == historical_var(turbulent_now)
    assert filtered_historical_var(turbulent_now, 0.99, PARAMS) > 2 * filtered_historical_var(
        calm_now, 0.99, PARAMS
    )


def test_parameters_are_estimated_when_not_given():
    returns = np.random.default_rng(3).normal(scale=0.01, size=500)
    expected = filtered_historical_var(returns, 0.99, fit_garch(returns))
    assert filtered_historical_var(returns, 0.99) == expected


def test_no_look_ahead_with_scheduled_refits():
    # A crash on day 280 must not reach any forecast until day 281, whether
    # through the window or through the refitted parameters
    dates = pd.date_range("2020-01-01", periods=320, freq="B")
    returns = pd.Series(np.random.default_rng(4).normal(scale=0.01, size=320), index=dates)
    crashed = returns.copy()
    crashed.iloc[280] = -0.20

    def forecast(series):
        return rolling_forecast(
            series, filtered_historical_var, window=250, fit=fit_garch, refit_every=10
        )

    before, after = forecast(returns), forecast(crashed)
    pd.testing.assert_series_equal(before.iloc[:31], after.iloc[:31])
    assert not np.allclose(before.iloc[31:], after.iloc[31:])
