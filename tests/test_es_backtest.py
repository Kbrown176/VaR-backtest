import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from var_backtest.es_backtest import acerbi_szekely_test, mcneil_frey_test

LEVEL = 0.975
VAR = norm.ppf(LEVEL)
ES = norm.pdf(VAR) / (1 - LEVEL)


def forecasts(value, index):
    return pd.Series(value, index=index)


def run(test, returns, var=VAR, es=ES, **options):
    returns = pd.Series(returns)
    index = returns.index
    return test(returns, forecasts(var, index), forecasts(es, index), **options)


def test_mcneil_frey_statistic_by_hand():
    # Losses of 3 and 5 exceed VaR of 2. Against ES of 4: 0.75 and 1.25
    returns = [0.0, -3.0, 1.0, -5.0, -1.0]
    assert run(mcneil_frey_test, returns, var=2, es=4).statistic == pytest.approx(0)
    assert run(mcneil_frey_test, returns, var=2, es=2).statistic == pytest.approx(1)


def test_acerbi_szekely_statistic_by_hand():
    # 5 days at 80% should give one violation. Losses of 3 and 5 against ES of
    # 4 sum to 2, twice what was forecast
    returns = [0.0, -3.0, 1.0, -5.0, -1.0]
    result = run(acerbi_szekely_test, returns, var=2, es=4, level=0.8)
    assert result.statistic == pytest.approx(1)


def test_acerbi_szekely_critical_value_matches_the_paper():
    # Over 250 normal days the paper's 5% critical value is -0.70, which is
    # 0.70 with the sign used here
    samples = np.random.default_rng(0).normal(size=(20_000, 250))
    statistics = np.where(-samples > VAR, -samples / ES, 0).mean(axis=1) / (1 - LEVEL) - 1
    assert np.quantile(statistics, 0.95) == pytest.approx(0.70, abs=0.02)


@pytest.mark.parametrize("test", [mcneil_frey_test, acerbi_szekely_test])
def test_correct_forecasts_are_rejected_about_5_percent_of_the_time(test):
    samples = np.random.default_rng(1).normal(size=(400, 2000))
    p_values = [run(test, row, resamples=300).p_value for row in samples]
    assert 0.02 < np.mean(np.array(p_values) < 0.05) < 0.09


@pytest.mark.parametrize("test", [mcneil_frey_test, acerbi_szekely_test])
def test_es_that_is_too_low_is_rejected(test):
    # Violations are rare, so a 20% error takes many days to show up clearly
    returns = np.random.default_rng(2).normal(size=20_000)
    assert run(test, returns, es=0.8 * ES, resamples=1000).p_value < 0.01


@pytest.mark.parametrize("test", [mcneil_frey_test, acerbi_szekely_test])
def test_es_that_is_too_high_is_not_rejected(test):
    # The tests are one-sided: caution is not counted as a failure
    returns = np.random.default_rng(2).normal(size=5000)
    assert run(test, returns, es=1.5 * ES).p_value > 0.5


def test_only_the_joint_test_notices_too_many_violations():
    # Violations are the right size on average but happen twice as often
    rng = np.random.default_rng(3)
    returns = np.where(rng.random(5000) < 2 * (1 - LEVEL), -ES * rng.uniform(0.9, 1.1, 5000), 0.0)
    assert run(mcneil_frey_test, returns).p_value > 0.05
    assert run(acerbi_szekely_test, returns).p_value < 0.01


def test_results_are_reproducible():
    returns = np.random.default_rng(4).normal(size=1000)
    assert run(mcneil_frey_test, returns) == run(mcneil_frey_test, returns)


def test_mismatched_forecasts_and_too_few_violations_raise():
    returns = pd.Series([-3.0, 0.0, 0.0])
    var, es = forecasts(2.0, returns.index), forecasts(3.0, returns.index)
    with pytest.raises(ValueError, match="same days"):
        mcneil_frey_test(returns, var, es.iloc[1:])
    with pytest.raises(ValueError, match="two violations"):
        mcneil_frey_test(returns, var, es)
