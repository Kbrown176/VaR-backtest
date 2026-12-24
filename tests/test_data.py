import numpy as np
import pandas as pd
import pytest

from var_backtest import data


@pytest.fixture
def prices():
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    return pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]}, index=dates)


def test_simple_returns(prices):
    returns = data.simple_returns(prices)
    assert len(returns) == 2
    assert np.allclose(returns["A"], [0.10, -0.10])
    assert np.allclose(returns["B"], [0.00, 0.10])


def test_portfolio_return_is_weighted_average(prices):
    portfolio = data.portfolio_returns(data.simple_returns(prices), {"A": 0.6, "B": 0.4})
    assert np.allclose(portfolio, [0.06, -0.02])


def test_weights_are_matched_by_ticker_not_position(prices):
    returns = data.simple_returns(prices)
    one = data.portfolio_returns(returns, {"A": 0.6, "B": 0.4})
    other = data.portfolio_returns(returns, {"B": 0.4, "A": 0.6})
    assert np.allclose(one, other)


@pytest.mark.parametrize("weights", [{"A": 0.6, "B": 0.6}, {"A": 1.0}, {"A": 0.5, "C": 0.5}])
def test_bad_weights_are_rejected(prices, weights):
    with pytest.raises(ValueError):
        data.portfolio_returns(data.simple_returns(prices), weights)


def test_prices_are_downloaded_once_then_cached(prices, tmp_path, monkeypatch):
    calls = []

    def fake_download(tickers, start, end):
        calls.append(tickers)
        return prices[["B", "A"]]

    monkeypatch.setattr(data, "_download", fake_download)
    first = data.load_prices(["A", "B"], "2024-01-01", "2024-01-04", cache_dir=tmp_path)
    second = data.load_prices(["A", "B"], "2024-01-01", "2024-01-04", cache_dir=tmp_path)

    assert len(calls) == 1
    assert list(first.columns) == ["A", "B"]
    assert np.allclose(first, second)
    assert (first.index == second.index).all()


def test_only_dates_with_every_ticker_are_kept(prices, tmp_path, monkeypatch):
    prices.iloc[1, 0] = np.nan
    monkeypatch.setattr(data, "_download", lambda *args: prices)
    loaded = data.load_prices(["A", "B"], "2024-01-01", "2024-01-04", cache_dir=tmp_path)
    assert len(loaded) == 2


def test_failed_ticker_raises_and_is_not_cached(prices, tmp_path, monkeypatch):
    prices["B"] = np.nan
    monkeypatch.setattr(data, "_download", lambda *args: prices)
    with pytest.raises(ValueError, match="B"):
        data.load_prices(["A", "B"], "2024-01-01", "2024-01-04", cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
