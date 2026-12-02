"""Regression tests for statistical estimates and input validation."""

import math

import pytest
from scipy.stats import beta, chi2

from benchmark.reporter import (
    StatisticalMetrics,
    clopper_pearson_interval,
    mcnemar_test,
    wilson_score_interval,
)


@pytest.mark.parametrize("passed,total", [(0, 10), (10, 10), (3, 10), (56, 70)])
def test_exact_binomial_interval(passed, total):
    lower, upper = clopper_pearson_interval(passed, total)
    expected_lower = beta.ppf(0.025, passed, total - passed + 1) if passed else 0
    expected_upper = beta.ppf(0.975, passed + 1, total - passed) if passed < total else 1
    assert lower == pytest.approx(expected_lower)
    assert upper == pytest.approx(expected_upper)


def test_intervals_handle_empty_samples_and_custom_confidence():
    assert clopper_pearson_interval(0, 0) == (0, 0)
    assert wilson_score_interval(0, 0) == (0, 0)
    narrow = wilson_score_interval(5, 10, confidence=0.8)
    wide = wilson_score_interval(5, 10, confidence=0.95)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]


@pytest.mark.parametrize("passed,total,confidence", [
    (-1, 10, 0.95), (11, 10, 0.95), (0, -1, 0.95),
    (1.5, 10, 0.95), (True, 10, 0.95), (1, 10, 0), (1, 10, 1),
    (1, 10, float("nan")),
])
def test_intervals_reject_invalid_inputs(passed, total, confidence):
    for interval in (wilson_score_interval, clopper_pearson_interval):
        with pytest.raises(ValueError):
            interval(passed, total, confidence)


@pytest.mark.parametrize("b,c", [(10, 1), (1, 10), (5, 5), (30, 1), (0, 0)])
def test_mcnemar_matches_chi_square_survival_function(b, c):
    statistic, p_value = mcnemar_test([True] * b + [False] * c, [False] * b + [True] * c)
    assert p_value == pytest.approx(chi2.sf(statistic, 1))
    if (b, c) == (10, 1):
        assert p_value < 0.05


def test_bernoulli_std_gives_expected_standard_error():
    stats = StatisticalMetrics.from_pass_counts(50, 100)
    assert stats.std / math.sqrt(stats.n_samples) == pytest.approx(0.05)
