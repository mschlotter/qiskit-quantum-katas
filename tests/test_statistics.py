"""Regression tests for statistical estimates and input validation."""


import pytest
from scipy.stats import beta, chi2

from benchmark.reporter import (
    clopper_pearson_interval,
    mcnemar_test,
)


@pytest.mark.parametrize("passed,total", [(0, 10), (10, 10), (3, 10), (56, 70)])
def test_exact_binomial_interval(passed, total):
    lower, upper = clopper_pearson_interval(passed, total)
    expected_lower = beta.ppf(0.025, passed, total - passed + 1) if passed else 0
    expected_upper = beta.ppf(0.975, passed + 1, total - passed) if passed < total else 1
    assert lower == pytest.approx(expected_lower)
    assert upper == pytest.approx(expected_upper)


@pytest.mark.parametrize("b,c", [(10, 1), (1, 10), (5, 5), (30, 1), (0, 0)])
def test_mcnemar_matches_chi_square_survival_function(b, c):
    statistic, p_value = mcnemar_test([True] * b + [False] * c, [False] * b + [True] * c)
    assert p_value == pytest.approx(chi2.sf(statistic, 1))
    if (b, c) == (10, 1):
        assert p_value < 0.05


