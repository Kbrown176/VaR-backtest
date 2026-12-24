import numpy as np
import pytest

from var_backtest.historical import historical_var


def test_known_order_statistic():
    # 99 losses of 1, 2, ..., 99: position 0.95 * 100 = 95 in the sorted list
    returns = -np.arange(1, 100)
    assert historical_var(returns, 0.95) == pytest.approx(95)


def test_order_of_returns_does_not_matter():
    rng = np.random.default_rng(0)
    returns = rng.normal(size=500)
    assert historical_var(returns) == historical_var(rng.permutation(returns))


def test_scales_with_position_and_shifts_with_mean():
    returns = np.random.default_rng(1).normal(size=500)
    var = historical_var(returns)
    assert historical_var(3 * returns) == pytest.approx(3 * var)
    assert historical_var(returns + 0.5) == pytest.approx(var - 0.5)


@pytest.mark.parametrize("draw", ["normal", "standard_exponential"])
def test_next_loss_exceeds_var_with_the_stated_probability(draw):
    # Distribution-free property of the (n + 1) quantile rule: 5% of the
    # time here, whatever the returns are drawn from
    rng = np.random.default_rng(2)
    samples = getattr(rng, draw)(size=(20_000, 100))
    violations = [row[-1] < -historical_var(row[:-1], 0.95) for row in samples]
    standard_error = np.sqrt(0.05 * 0.95 / len(violations))
    assert abs(np.mean(violations) - 0.05) < 4 * standard_error


def test_too_few_returns_raises():
    returns = np.random.default_rng(3).normal(size=99)
    historical_var(returns, 0.99)
    with pytest.raises(ValueError):
        historical_var(returns[:98], 0.99)
