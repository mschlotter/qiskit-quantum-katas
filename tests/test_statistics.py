"""Regression tests for statistical estimates and input validation."""

import math

import pytest
from scipy.stats import beta, chi2, t

from benchmark.reporter import (
    StatisticalMetrics,
    clopper_pearson_interval,
    format_statistical_comparison,
    generate_report,
    mcnemar_test,
    pass_at_k,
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


def test_pass_at_k_uses_attempt_counts_only():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 3, 3) == pytest.approx(1 - math.comb(7, 3) / math.comb(10, 3))
    assert pass_at_k(3, 0, 3) == 0
    assert pass_at_k(3, 1, 3) == 1
    stats = StatisticalMetrics.from_pass_counts(56, 70)
    assert not hasattr(stats, "pass_at_3")


@pytest.mark.parametrize("n,c,k", [(3, 56, 3), (3, 1, 4), (3, 1, 0), (0, 0, 1)])
def test_pass_at_k_rejects_invalid_inputs(n, c, k):
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


@pytest.mark.parametrize("b,c", [(10, 1), (1, 10), (5, 5), (30, 1), (0, 0)])
def test_mcnemar_matches_chi_square_survival_function(b, c):
    statistic, p_value = mcnemar_test([True] * b + [False] * c, [False] * b + [True] * c)
    assert p_value == pytest.approx(chi2.sf(statistic, 1))
    if (b, c) == (10, 1):
        assert p_value < 0.05


def test_standard_error_is_not_divided_by_sample_size_twice():
    stats = StatisticalMetrics.from_pass_counts(50, 100)
    assert stats.std / math.sqrt(stats.n_samples) == pytest.approx(0.05)
    report = generate_report({
        "model_id": "m", "total_tasks": 100, "passed_tasks": 50, "pass_rate": 0.5,
    })
    assert "0.050" in format_statistical_comparison([report])


def test_repeated_run_confidence_interval_uses_student_t():
    stats = StatisticalMetrics.from_multiple_runs([0.4, 0.5, 0.6])
    margin = t.ppf(0.975, 2) * stats.std / math.sqrt(3)
    assert stats.ci_lower == pytest.approx(0.5 - margin)
    assert stats.ci_upper == pytest.approx(0.5 + margin)
    single = StatisticalMetrics.from_multiple_runs([0.5])
    assert (single.ci_lower, single.ci_upper) == (0, 1)
    with pytest.raises(ValueError):
        StatisticalMetrics.from_multiple_runs([float("nan")])
