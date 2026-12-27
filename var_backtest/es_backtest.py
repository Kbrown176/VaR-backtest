import numpy as np

from var_backtest.coverage import TestResult


def mcneil_frey_test(returns, var, es, resamples=10_000, seed=0):
    """McNeil and Frey (2000) test that losses beyond VaR are as big as ES says.

    Looks only at the days when VaR was exceeded. If ES is right, the loss as
    a proportion of ES averages 1 on those days, so loss / ES - 1 averages 0.
    How often VaR is exceeded does not matter here. Dividing by ES, where the
    original paper divides by volatility, needs nothing but the forecasts.

    A positive statistic means losses were worse than forecast. The p-value is
    one-sided: small when ES is too low.
    """
    losses, var, es = _align(returns, var, es)
    beyond = losses > var
    if beyond.sum() < 2:
        raise ValueError("At least two violations are needed to test their size")
    return _mean_above_zero(losses[beyond] / es[beyond] - 1, resamples, seed)


def acerbi_szekely_test(returns, var, es, level=0.975, resamples=10_000, seed=0):
    """Acerbi and Szekely (2014) joint test of how often and how badly VaR fails.

    Their second statistic, with the sign reversed so that positive means
    losses were worse than forecast. Every day counts: loss / ES on violation
    days and 0 on others, over the 1 - level of days that should be
    violations. If VaR and ES are both right this averages 1. A statistic of
    0.5 means the total loss beyond VaR was 50% more than forecast.

    The original paper simulates p-values from each model's full distribution.
    A bootstrap is used instead, so that models without one can be tested too.
    """
    losses, var, es = _align(returns, var, es)
    shares = np.where(losses > var, losses / es, 0) / (1 - level)
    return _mean_above_zero(shares - 1, resamples, seed)


def _align(returns, var, es):
    if not var.index.equals(es.index):
        raise ValueError("VaR and ES forecasts must cover the same days")
    return -returns.loc[var.index].to_numpy(), var.to_numpy(), es.to_numpy()


def _mean_above_zero(values, resamples, seed):
    """Bootstrap test that a mean is zero, against it being positive.

    Resamples the values after shifting their mean to zero, and compares
    t-statistics rather than means because that copes better with skewed data
    (Efron and Tibshirani, 1993). Days are treated as independent, which is
    true of a correct model, so clustered violations also lower the p-value.
    """
    rng = np.random.default_rng(seed)
    n = len(values)

    def t_statistic(sample):
        spread = sample.std(axis=-1, ddof=1)
        # A resample can miss every violation and have no spread. It then sits
        # as far below zero as possible, so it never counts as extreme.
        with np.errstate(divide="ignore"):
            return np.where(spread > 0, sample.mean(axis=-1) * np.sqrt(n) / spread, -np.inf)

    observed = t_statistic(values)
    centred = values - values.mean()
    extreme = 0
    # Resample in batches of about a million values to keep memory use small
    batch = max(1, 1_000_000 // n)
    for start in range(0, resamples, batch):
        rows = min(batch, resamples - start)
        draws = centred[rng.integers(n, size=(rows, n))]
        extreme += np.sum(t_statistic(draws) >= observed)
    return TestResult(float(values.mean()), float((extreme + 1) / (resamples + 1)))
