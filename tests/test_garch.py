import numpy as np
import pytest

from var_backtest.garch import GarchParams, fit_garch, garch_variance, log_likelihood

TRUE = GarchParams(omega=2e-6, alpha=0.08, beta=0.90)


def simulate(params, n, seed=0):
    shocks = np.random.default_rng(seed).normal(size=n)
    returns = np.empty(n)
    variance = params.omega / (1 - params.alpha - params.beta)
    for t in range(n):
        returns[t] = np.sqrt(variance) * shocks[t]
        variance = params.omega + params.alpha * returns[t] ** 2 + params.beta * variance
    return returns


def test_variance_matches_the_recursion_written_out():
    returns = simulate(TRUE, 200)
    expected = [np.mean(returns**2)]
    for r in returns:
        expected.append(TRUE.omega + TRUE.alpha * r**2 + TRUE.beta * expected[-1])
    assert np.allclose(garch_variance(returns, TRUE), expected, rtol=1e-12)


def test_each_variance_uses_only_earlier_returns():
    # Same squares in a different order after day 50 keeps the starting
    # variance fixed, so days up to and including 50 must not change
    returns = simulate(TRUE, 100)
    reordered = np.concatenate([returns[:50], returns[50:][::-1]])
    before, after = garch_variance(returns, TRUE), garch_variance(reordered, TRUE)
    assert np.allclose(before[:51], after[:51])
    assert not np.isclose(before[51], after[51])


def test_likelihood_with_constant_variance_is_the_normal_one():
    returns = np.array([0.01, -0.02, 0.015])
    variance = np.mean(returns**2)
    expected = -1.5 * np.log(2 * np.pi * variance) - 1.5
    assert log_likelihood(returns, GarchParams(variance, 0, 0)) == pytest.approx(expected)


def test_parameters_are_recovered_from_a_long_simulation():
    fitted = fit_garch(simulate(TRUE, 50_000))
    assert fitted.omega == pytest.approx(TRUE.omega, rel=0.15)
    assert fitted.alpha == pytest.approx(TRUE.alpha, abs=0.01)
    assert fitted.beta == pytest.approx(TRUE.beta, abs=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_fit_beats_the_true_parameters_and_stays_stationary(seed):
    # In-sample, the maximum can never be below the likelihood of the truth
    returns = simulate(TRUE, 500, seed)
    fitted = fit_garch(returns)
    assert log_likelihood(returns, fitted) >= log_likelihood(returns, TRUE) - 1e-6
    assert fitted.alpha + fitted.beta < 1


def test_fit_does_not_depend_on_the_units_of_returns():
    returns = simulate(TRUE, 1000)
    decimal, percent = fit_garch(returns), fit_garch(100 * returns)
    assert percent.omega == pytest.approx(1e4 * decimal.omega, rel=1e-4)
    assert percent.alpha == pytest.approx(decimal.alpha, rel=1e-4)
    assert percent.beta == pytest.approx(decimal.beta, rel=1e-4)


def test_all_zero_returns_raise():
    with pytest.raises(ValueError):
        fit_garch(np.zeros(100))
