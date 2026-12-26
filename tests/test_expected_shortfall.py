import numpy as np
import pytest
from scipy.integrate import quad

from var_backtest.filtered import filtered_historical_es, filtered_historical_var
from var_backtest.historical import historical_es, historical_var
from var_backtest.parametric import (
    ewma_es,
    ewma_var,
    normal_es,
    normal_var,
    student_t_es,
    student_t_var,
)

PAIRS = [
    (historical_var, historical_es),
    (normal_var, normal_es),
    (student_t_var, student_t_es),
    (ewma_var, ewma_es),
    (filtered_historical_var, filtered_historical_es),
]


def fat_tailed_returns(n=500, seed=0):
    return 0.01 * np.random.default_rng(seed).standard_t(4, size=n)


def test_historical_es_averages_the_worst_losses():
    returns = -np.arange(1, 101)
    assert historical_es(returns, 0.95) == pytest.approx(np.mean([96, 97, 98, 99, 100]))


def test_historical_es_counts_part_of_a_day():
    # 2.5% of 100 days is 2.5 days: the worst two in full and half the third
    returns = -np.arange(1, 101)
    assert historical_es(returns, 0.975) == pytest.approx((100 + 99 + 0.5 * 98) / 2.5)


def test_normal_es_known_value():
    returns = np.array([-1.0, 0.0, 1.0])
    assert normal_es(returns, 0.99) == pytest.approx(2.665214, abs=1e-6)


@pytest.mark.parametrize(
    "var, es", [(normal_var, normal_es), (student_t_var, student_t_es), (ewma_var, ewma_es)]
)
@pytest.mark.parametrize("level", [0.95, 0.975, 0.99])
def test_parametric_es_is_the_average_var_beyond_the_level(var, es, level):
    # The definition of ES, integrated numerically and independently of the
    # closed-form expressions in the code
    returns = fat_tailed_returns()
    total, _ = quad(lambda u: var(returns, u), level, 1, limit=200)
    assert es(returns, level) == pytest.approx(total / (1 - level), rel=1e-5)


@pytest.mark.parametrize("var, es", PAIRS)
@pytest.mark.parametrize("level", [0.95, 0.975, 0.99])
def test_es_is_at_least_var(var, es, level):
    for seed in range(10):
        returns = fat_tailed_returns(seed=seed)
        assert es(returns, level) >= var(returns, level)


@pytest.mark.parametrize("var, es", PAIRS)
def test_es_scales_with_position(var, es):
    returns = fat_tailed_returns()
    assert es(2 * returns, 0.975) == pytest.approx(2 * es(returns, 0.975), rel=1e-4)


def test_basel_levels_agree_for_a_normal():
    # Basel replaced 99% VaR with 97.5% ES, chosen so that the two are nearly
    # equal when returns are normal and ES is larger when tails are fatter
    normal = np.random.default_rng(1).normal(size=500)
    assert normal_es(normal, 0.975) == pytest.approx(normal_var(normal, 0.99), rel=0.01)
    assert student_t_es(normal, 0.975, df=3) > 1.05 * student_t_var(normal, 0.99, df=3)


def test_historical_es_never_penalises_diversification():
    # ES of a combined position is at most the sum of its parts, which is not
    # guaranteed for VaR
    a, b = fat_tailed_returns(seed=1), fat_tailed_returns(seed=2)
    assert historical_es(a + b, 0.99) <= historical_es(a, 0.99) + historical_es(b, 0.99)


def test_too_few_returns_raises():
    with pytest.raises(ValueError):
        historical_es(fat_tailed_returns(98), 0.99)
