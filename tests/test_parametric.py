import numpy as np
import pytest

from var_backtest.parametric import (
    ewma_var,
    ewma_volatility,
    fit_degrees_of_freedom,
    normal_var,
    student_t_var,
)


def test_normal_var_known_value():
    # Mean 0 and sample standard deviation exactly 1, so VaR is the z-score
    returns = np.array([-1.0, 0.0, 1.0])
    assert normal_var(returns, 0.99) == pytest.approx(2.326348, abs=1e-6)
    assert normal_var(returns, 0.95) == pytest.approx(1.644854, abs=1e-6)


def test_normal_var_scales_with_position_and_shifts_with_mean():
    returns = np.random.default_rng(0).normal(size=500)
    var = normal_var(returns)
    assert normal_var(3 * returns) == pytest.approx(3 * var)
    assert normal_var(returns + 0.5) == pytest.approx(var - 0.5)


def test_student_t_var_known_value():
    # t quantile 3.746947 with 4 degrees of freedom, times sqrt(2 / 4) to give
    # the distribution the sample's standard deviation of 1
    returns = np.array([-1.0, 0.0, 1.0])
    assert student_t_var(returns, 0.99, df=4) == pytest.approx(3.746947 * np.sqrt(0.5), abs=1e-6)


def test_fat_tails_raise_var_far_out_but_lower_it_closer_in():
    # With the volatility fixed, fatter tails must be paid for by a thinner
    # middle, so the ordering against the normal flips between levels
    returns = np.random.default_rng(3).normal(size=500)
    assert student_t_var(returns, 0.99, df=4) > normal_var(returns, 0.99)
    assert student_t_var(returns, 0.95, df=4) < normal_var(returns, 0.95)


def test_student_t_approaches_normal_as_df_grows():
    returns = np.random.default_rng(4).normal(size=500)
    assert student_t_var(returns, 0.99, df=1e6) == pytest.approx(normal_var(returns), rel=1e-4)


@pytest.mark.parametrize("df", [5, 10])
def test_degrees_of_freedom_are_recovered(df):
    returns = 0.01 * np.random.default_rng(5).standard_t(df, size=100_000)
    assert fit_degrees_of_freedom(returns) == pytest.approx(df, rel=0.1)


def test_normal_returns_give_many_degrees_of_freedom():
    returns = np.random.default_rng(6).normal(size=100_000)
    assert fit_degrees_of_freedom(returns) > 50


def test_ewma_matches_the_riskmetrics_recursion():
    # Over a long window the starting value no longer matters, so the
    # weighted sum must agree with s2 = decay * s2 + (1 - decay) * r^2
    returns = np.random.default_rng(1).normal(scale=0.01, size=1000)
    variance = returns[0] ** 2
    for r in returns[1:]:
        variance = 0.94 * variance + 0.06 * r**2
    assert ewma_volatility(returns, 0.94) == pytest.approx(np.sqrt(variance))


def test_ewma_of_constant_size_moves_is_that_size():
    returns = 0.02 * np.array([1, -1, 1, 1, -1])
    assert ewma_volatility(returns) == pytest.approx(0.02)
    assert ewma_var(returns, 0.99) == pytest.approx(0.02 * 2.326348, abs=1e-7)


def test_ewma_reacts_faster_than_equal_weights_when_volatility_jumps():
    rng = np.random.default_rng(2)
    calm, stressed = rng.normal(scale=0.005, size=480), rng.normal(scale=0.03, size=20)
    calm_then_stressed = np.concatenate([calm, stressed])
    stressed_then_calm = np.concatenate([stressed, calm])
    assert ewma_var(calm_then_stressed) > 2 * normal_var(calm_then_stressed)
    assert ewma_var(stressed_then_calm) < normal_var(stressed_then_calm)


@pytest.mark.parametrize("decay", [0, 1, 1.5])
def test_bad_decay_raises(decay):
    with pytest.raises(ValueError):
        ewma_volatility([0.01, -0.01], decay)
