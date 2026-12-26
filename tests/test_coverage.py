import numpy as np
import pytest

from var_backtest.coverage import kupiec_test


def make_hits(count, days):
    hits = np.zeros(days, dtype=bool)
    hits[:count] = True
    return hits


def test_kupiec_published_example():
    # J.P. Morgan's 1998 results: 20 violations of a 95% VaR in 252 days,
    # for which Jorion (Value at Risk, ch. 6) reports a statistic of 3.91
    result = kupiec_test(make_hits(20, 252), 0.95)
    assert result.statistic == pytest.approx(3.91, abs=0.005)
    assert result.p_value < 0.05


@pytest.mark.parametrize(
    "level, days, lowest, highest",
    [
        (0.99, 510, 2, 10),
        (0.99, 1000, 5, 16),
        (0.95, 255, 7, 20),
        (0.95, 510, 17, 35),
        (0.95, 1000, 38, 64),
    ],
)
def test_kupiec_acceptance_ranges_match_the_published_table(level, days, lowest, highest):
    # Violation counts not rejected at 5% significance (Kupiec, 1995)
    accepted = [n for n in range(days // 4) if kupiec_test(make_hits(n, days), level).p_value > 0.05]
    assert (accepted[0], accepted[-1]) == (lowest, highest)


def test_kupiec_is_zero_when_the_count_is_exactly_right():
    result = kupiec_test(make_hits(10, 1000), 0.99)
    assert result.statistic == pytest.approx(0, abs=1e-9)
    assert result.p_value == pytest.approx(1, abs=1e-4)


def test_kupiec_rejects_a_model_that_is_never_violated():
    # No violations in 1,000 days at 99% has probability 0.99^1000, so the
    # statistic is -2 log(0.99^1000)
    result = kupiec_test(make_hits(0, 1000), 0.99)
    assert result.statistic == pytest.approx(-2000 * np.log(0.99))
    assert result.p_value < 0.001


def test_kupiec_ignores_the_order_of_violations():
    hits = make_hits(20, 1000)
    shuffled = np.random.default_rng(0).permutation(hits)
    assert kupiec_test(hits) == kupiec_test(shuffled)


def test_no_days_raises():
    with pytest.raises(ValueError):
        kupiec_test([])
