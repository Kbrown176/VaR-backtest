from typing import NamedTuple

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2


class TestResult(NamedTuple):
    """A likelihood ratio statistic and its p-value.

    A small p-value is evidence against the VaR model.
    """

    __test__ = False  # Stops pytest from mistaking this for a test class

    statistic: float
    p_value: float


def _bernoulli_log_likelihood(violations, days, probability):
    # xlogy treats 0 * log(0) as 0, so no violations at all is not an error
    return xlogy(violations, probability) + xlogy(days - violations, 1 - probability)


def kupiec_test(hits, level=0.99):
    """Kupiec (1995) test that violations happen as often as the level says.

    Compares the likelihood of the observed count when the violation rate is
    1 - level with its likelihood at the observed rate. Too few violations
    count against a model as well as too many.
    """
    hits = np.asarray(hits, dtype=bool)
    days, count = len(hits), int(hits.sum())
    if days == 0:
        raise ValueError("At least one day is needed to test a model")
    promised = _bernoulli_log_likelihood(count, days, 1 - level)
    observed = _bernoulli_log_likelihood(count, days, count / days)
    # Rounding can leave a perfect match a hair below zero
    statistic = max(0.0, float(2 * (observed - promised)))
    return TestResult(statistic, float(chi2.sf(statistic, df=1)))
