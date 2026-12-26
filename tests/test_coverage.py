import numpy as np
import pytest

from var_backtest.coverage import conditional_coverage_test, independence_test, kupiec_test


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


def test_independence_matches_the_formula_written_out():
    # Transitions: calm-calm 3, calm-hit 2, hit-calm 2, hit-hit 1
    hits = [0, 0, 1, 1, 0, 0, 0, 1, 0]
    separate = 3 * np.log(3 / 5) + 2 * np.log(2 / 5) + 2 * np.log(2 / 3) + np.log(1 / 3)
    same = 5 * np.log(5 / 8) + 3 * np.log(3 / 8)
    assert independence_test(hits).statistic == pytest.approx(2 * (separate - same))


def test_independence_catches_clustering_that_kupiec_cannot():
    # Exactly the promised 50 violations in 1,000 days, but in runs of five
    clustered = np.zeros(1000, dtype=bool)
    for start in range(0, 1000, 100):
        clustered[start : start + 5] = True
    assert kupiec_test(clustered, 0.95).p_value > 0.99
    assert independence_test(clustered).p_value < 0.001
    assert conditional_coverage_test(clustered, 0.95).p_value < 0.001


def test_combined_statistic_is_the_sum_with_two_degrees_of_freedom():
    hits = np.random.default_rng(1).random(1000) < 0.07
    combined = conditional_coverage_test(hits, 0.95)
    parts = kupiec_test(hits, 0.95).statistic + independence_test(hits).statistic
    assert combined.statistic == pytest.approx(parts)
    # A chi-squared variable with two degrees of freedom has tail exp(-x / 2)
    assert combined.p_value == pytest.approx(np.exp(-parts / 2))


@pytest.mark.parametrize(
    "test",
    [
        lambda hits: kupiec_test(hits, 0.95),
        independence_test,
        lambda hits: conditional_coverage_test(hits, 0.95),
    ],
)
def test_a_correct_model_is_rejected_about_5_percent_of_the_time(test):
    samples = np.random.default_rng(2).random((2000, 2500)) < 0.05
    rejection_rate = np.mean([test(hits).p_value < 0.05 for hits in samples])
    assert 0.03 < rejection_rate < 0.07


def test_no_violations_is_not_evidence_of_clustering():
    result = independence_test(np.zeros(500, dtype=bool))
    assert result.statistic == pytest.approx(0)
    assert result.p_value == pytest.approx(1)


def test_independence_needs_two_days():
    with pytest.raises(ValueError):
        independence_test([True])
