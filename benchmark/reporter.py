"""Results reporting for quantum katas benchmark."""

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Optional

# =============================================================================
# Statistical Analysis Functions
# =============================================================================


def wilson_score_interval(
    successes: int, trials: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Calculate Wilson score confidence interval for a proportion.

    More accurate than normal approximation, especially for small samples
    or proportions near 0 or 1.

    Args:
        successes: Number of successes
        trials: Total number of trials
        confidence: Confidence level (default: 0.95 for 95% CI)

    Returns:
        (lower_bound, upper_bound) tuple
    """
    _validate_counts(successes, trials, confidence)
    if trials == 0:
        return (0.0, 0.0)

    z = NormalDist().inv_cdf((1 + confidence) / 2)

    p = successes / trials
    denominator = 1 + z**2 / trials

    center = (p + z**2 / (2 * trials)) / denominator
    margin = (z / denominator) * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))

    return (max(0.0, center - margin), min(1.0, center + margin))


def clopper_pearson_interval(
    successes: int, trials: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Calculate an exact two-sided binomial confidence interval.

    Args:
        successes: Number of successes.
        trials: Number of trials.
        confidence: Confidence level between zero and one.

    Returns:
        Lower and upper confidence bounds.
    """
    _validate_counts(successes, trials, confidence)
    if trials == 0:
        return (0.0, 0.0)
    from scipy.special import betaincinv

    alpha = (1 - confidence) / 2
    lower = betaincinv(successes, trials - successes + 1, alpha) if successes else 0.0
    upper = (
        betaincinv(successes + 1, trials - successes, 1 - alpha)
        if successes < trials else 1.0
    )
    return float(lower), float(upper)


def _validate_counts(successes: int, trials: int, confidence: float = 0.95) -> None:
    """Reject invalid binomial counts and confidence levels."""
    if (
        isinstance(successes, bool) or not isinstance(successes, int)
        or isinstance(trials, bool) or not isinstance(trials, int)
        or not 0 <= successes <= trials
    ):
        raise ValueError("Counts must be integers with 0 <= successes <= trials")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Calculate pass@k metric.

    Estimates probability of passing at least once in k attempts,
    given n total runs with c successes.

    Based on Chen et al. "Evaluating Large Language Models Trained on Code"

    Args:
        n: Total number of runs
        c: Number of successful runs
        k: Number of attempts to consider

    Returns:
        Estimated pass@k probability
    """
    _validate_counts(c, n)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n:
        raise ValueError("k must be an integer with 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def calculate_variance(values: list[float]) -> float:
    """Calculate sample variance."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / (len(values) - 1)


def calculate_std(values: list[float]) -> float:
    """Calculate sample standard deviation."""
    return math.sqrt(calculate_variance(values))


@dataclass
class StatisticalMetrics:
    """Statistical metrics for benchmark results."""

    mean: float
    std: float
    variance: float
    ci_lower: float  # 95% confidence interval lower bound
    ci_upper: float  # 95% confidence interval upper bound
    n_samples: int

    @classmethod
    def from_pass_counts(cls, passed: int, total: int) -> "StatisticalMetrics":
        """Create metrics from pass/fail counts."""
        _validate_counts(passed, total)
        if total == 0:
            return cls(
                mean=0.0, std=0.0, variance=0.0,
                ci_lower=0.0, ci_upper=0.0, n_samples=0
            )

        mean = passed / total
        ci_lower, ci_upper = wilson_score_interval(passed, total)

        # Bernoulli outcome variance; standard error is std / sqrt(n_samples).
        variance = mean * (1 - mean)
        std = math.sqrt(variance)

        return cls(
            mean=mean,
            std=std,
            variance=variance,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n_samples=total,
        )

    @classmethod
    def from_multiple_runs(cls, pass_rates: list[float]) -> "StatisticalMetrics":
        """Create metrics from multiple run pass rates."""
        if not pass_rates:
            return cls(
                mean=0.0, std=0.0, variance=0.0,
                ci_lower=0.0, ci_upper=0.0, n_samples=0
            )

        if any(not 0 <= rate <= 1 for rate in pass_rates):
            raise ValueError("Pass rates must be between zero and one")
        n = len(pass_rates)
        mean = sum(pass_rates) / n
        variance = calculate_variance(pass_rates)
        std = math.sqrt(variance)

        # A single observation cannot estimate between-run uncertainty.
        se = std / math.sqrt(n) if n > 0 else 0
        from scipy.special import stdtrit

        critical = float(stdtrit(n - 1, 0.975)) if n > 1 else 0.0
        ci_lower = max(0.0, mean - critical * se) if n > 1 else 0.0
        ci_upper = min(1.0, mean + critical * se) if n > 1 else 1.0

        return cls(
            mean=mean,
            std=std,
            variance=variance,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n_samples=n,
        )


def mcnemar_test(model_a_correct: list[bool], model_b_correct: list[bool]) -> tuple[float, float]:
    """Perform McNemar's test for paired comparison.

    Tests whether two models have significantly different error rates.

    Args:
        model_a_correct: List of True/False for each task for model A
        model_b_correct: List of True/False for each task for model B

    Returns:
        (chi_squared_statistic, p_value)
    """
    if len(model_a_correct) != len(model_b_correct):
        raise ValueError("Lists must have same length")

    # Count discordant pairs
    b = sum(1 for a, b_val in zip(model_a_correct, model_b_correct) if a and not b_val)
    c = sum(1 for a, b_val in zip(model_a_correct, model_b_correct) if not a and b_val)

    if b + c == 0:
        return (0.0, 1.0)  # No difference

    # McNemar's test with continuity correction
    chi_sq = (abs(b - c) - 1) ** 2 / (b + c)

    # Survival function of chi-square with one degree of freedom.
    p_value = math.erfc(math.sqrt(chi_sq / 2))

    return (chi_sq, p_value)


@dataclass
class CategoryStats:
    """Statistics for a category."""

    name: str
    total: int
    passed: int
    failed: int
    errors: int
    stats: Optional[StatisticalMetrics] = None

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total > 0 else 0.0

    def with_stats(self) -> "CategoryStats":
        """Return a copy with statistical metrics calculated."""
        stats = StatisticalMetrics.from_pass_counts(self.passed, self.total)
        return CategoryStats(
            name=self.name,
            total=self.total,
            passed=self.passed,
            failed=self.failed,
            errors=self.errors,
            stats=stats,
        )


@dataclass
class BenchmarkReport:
    """Comprehensive benchmark report."""

    model_id: str
    provider: str
    total_tasks: int
    passed: int
    failed: int
    errors: int
    pass_rate: float
    categories: list[CategoryStats]
    avg_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    error_breakdown: dict[str, int]
    stats: Optional[StatisticalMetrics] = None
    num_runs: int = 1
    variant: Optional[str] = None
    dataset: Optional[str] = None
    dataset_sha256: Optional[str] = None
    concurrency: Optional[int] = None

    @property
    def display_name(self) -> str:
        name = f"{self.model_id} [{self.variant}]" if self.variant else self.model_id
        if self.dataset and self.dataset_sha256:
            name += f" ({self.dataset}, {self.dataset_sha256[:12]})"
        return name


def load_results(path: Path) -> dict:
    """Load benchmark results from JSON file."""
    with open(path) as f:
        return json.load(f)


def load_all_results(results_dir: Path) -> list[tuple[Path, dict]]:
    """Load all benchmark results from a directory.

    Returns list of (path, results) tuples sorted by model name.
    """
    results_dir = Path(results_dir)
    results = []

    for path in results_dir.glob("*.json"):
        if path.name.startswith(("checkpoint_", "ablation_summary_")):
            continue
        try:
            data = load_results(path)
            results.append((path, data))
        except (json.JSONDecodeError, KeyError):
            continue

    return sorted(results, key=lambda x: x[1].get("model_id", ""))


def generate_report(results: dict, include_stats: bool = True) -> BenchmarkReport:
    """Generate a report from benchmark results.

    Args:
        results: Benchmark results dictionary
        include_stats: Whether to calculate statistical metrics (default: True)
    """
    # Calculate category stats
    category_data = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0, "errors": 0})

    total_latency = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    error_breakdown = defaultdict(int)

    for task_result in results.get("results", []):
        category = task_result["category"]
        category_data[category]["total"] += 1

        if task_result["evaluation"]["passed"]:
            category_data[category]["passed"] += 1
        elif task_result["evaluation"].get("error_message"):
            category_data[category]["errors"] += 1
            error_type = task_result["evaluation"].get("error_type", "Unknown")
            error_breakdown[error_type] += 1
        else:
            category_data[category]["failed"] += 1

        gen = task_result["generation"]
        total_latency += gen.get("latency_ms", 0)
        total_input_tokens += gen.get("input_tokens", 0)
        total_output_tokens += gen.get("output_tokens", 0)

    categories = [
        CategoryStats(
            name=name,
            total=data["total"],
            passed=data["passed"],
            failed=data["failed"],
            errors=data["errors"],
        ).with_stats() if include_stats else CategoryStats(
            name=name,
            total=data["total"],
            passed=data["passed"],
            failed=data["failed"],
            errors=data["errors"],
        )
        for name, data in sorted(category_data.items())
    ]

    num_results = len(results.get("results", []))
    passed = results.get("passed_tasks", 0)
    total = results.get("total_tasks", 0)

    # Calculate overall statistical metrics
    overall_stats = StatisticalMetrics.from_pass_counts(passed, total) if include_stats else None

    run_settings = results.get("run_settings") or {}
    return BenchmarkReport(
        model_id=results.get("model_id", "unknown"),
        provider=results.get("provider", "unknown"),
        total_tasks=total,
        passed=passed,
        failed=results.get("failed_tasks", 0),
        errors=results.get("error_tasks", 0),
        pass_rate=results.get("pass_rate", 0.0),
        categories=categories,
        avg_latency_ms=total_latency / num_results if num_results > 0 else 0,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        error_breakdown=dict(error_breakdown),
        variant=run_settings.get("variant"),
        dataset=run_settings.get("dataset"),
        dataset_sha256=run_settings.get("dataset_sha256"),
        concurrency=run_settings.get("concurrency"),
        stats=overall_stats,
    )


def format_markdown_report(report: BenchmarkReport, include_ci: bool = True) -> str:
    """Format report as markdown.

    Args:
        report: The benchmark report
        include_ci: Whether to include confidence intervals (default: True)
    """
    lines = [
        f"# Benchmark Report: {report.display_name}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Model | {report.display_name} |",
        f"| Provider | {report.provider} |",
        f"| Total Tasks | {report.total_tasks} |",
        f"| Passed | {report.passed} |",
        f"| Failed | {report.failed} |",
        f"| Errors | {report.errors} |",
        f"| **Pass Rate** | **{report.pass_rate:.1%}** |",
    ]

    # Add confidence interval if available
    if include_ci and report.stats:
        lines.append(f"| 95% CI | [{report.stats.ci_lower:.1%}, {report.stats.ci_upper:.1%}] |")

    lines.extend([
        f"| Avg Latency | {report.avg_latency_ms:.0f}ms |",
        f"| Total Input Tokens | {report.total_input_tokens:,} |",
        f"| Total Output Tokens | {report.total_output_tokens:,} |",
        "",
        "## Results by Category",
        "",
    ])

    # Header with optional CI column
    if include_ci:
        lines.append("| Category | Total | Passed | Pass Rate | 95% CI |")
        lines.append("|----------|-------|--------|-----------|--------|")
    else:
        lines.append("| Category | Total | Passed | Failed | Errors | Pass Rate |")
        lines.append("|----------|-------|--------|--------|--------|-----------|")

    for cat in report.categories:
        if include_ci and cat.stats:
            ci_str = f"[{cat.stats.ci_lower:.0%}, {cat.stats.ci_upper:.0%}]"
            lines.append(
                f"| {cat.name} | {cat.total} | {cat.passed} | {cat.pass_rate:.1%} | {ci_str} |"
            )
        else:
            lines.append(
                f"| {cat.name} | {cat.total} | {cat.passed} | {cat.failed} "
                f"| {cat.errors} | {cat.pass_rate:.1%} |"
            )

    if report.error_breakdown:
        lines.extend([
            "",
            "## Error Breakdown",
            "",
            "| Error Type | Count |",
            "|------------|-------|",
        ])
        for error_type, count in sorted(report.error_breakdown.items(), key=lambda x: -x[1]):
            lines.append(f"| {error_type} | {count} |")

    return "\n".join(lines)


def format_csv_report(report: BenchmarkReport) -> str:
    """Format report as CSV."""
    lines = ["category,total,passed,failed,errors,pass_rate"]
    for cat in report.categories:
        lines.append(f"{cat.name},{cat.total},{cat.passed},{cat.failed},{cat.errors},{cat.pass_rate:.4f}")
    return "\n".join(lines)


def save_report(
    report: BenchmarkReport,
    output_path: Path,
    format: str = "markdown",
):
    """Save report to file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "markdown":
        content = format_markdown_report(report)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".md")
    elif format == "csv":
        content = format_csv_report(report)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".csv")
    else:
        raise ValueError(f"Unknown format: {format}")

    with open(output_path, "w") as f:
        f.write(content)


def _format_table(
    headers: list[str], rows: list[list[str]], *,
    extra_headers: Optional[list[list[str]]] = None,
) -> list[str]:
    header_rows = [headers, *(extra_headers or [])]
    all_rows = [*header_rows, *rows]
    widths = [
        max(len(row[i]) for row in all_rows)
        for i in range(len(headers))
    ]

    def format_row(row: list[str]) -> str:
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |"

    return [
        *(format_row(row) for row in header_rows),
        "|" + "|".join("-" * (width + 2) for width in widths) + "|",
        *(format_row(row) for row in rows),
    ]


def _comparison_model_names(reports: list[BenchmarkReport]) -> dict[str, str]:
    model_ids = sorted({report.model_id for report in reports})
    names = {model_id: model_id for model_id in model_ids if len(model_id) <= 20}
    used = set(names.values())
    for model_id in model_ids:
        if model_id in names:
            continue
        name = model_id[:17] + "..."
        number = 2
        while name in used:
            suffix = f"~{number}"
            name = model_id[:20 - len(suffix)] + suffix
            number += 1
        names[model_id] = name
        used.add(name)
    return names


def _comparison_name(model_name: str) -> str:
    return f"{model_name:<20}"


def _comparison_tags(report: BenchmarkReport) -> tuple[str, str]:
    dataset_tag = ""
    flags_tag = ""
    if report.dataset and report.dataset_sha256:
        dataset = {
            "qiskit_quantumkatas": "katas",
            "qiskit-humaneval-standard": "hevl1",
            "qiskit-humaneval-hard": "hevl2",
        }.get(report.dataset, report.dataset)
        dataset_tag = f"({dataset}-{report.dataset_sha256[:4]})"
    if report.variant:
        parts = []
        for part in report.variant.split("_"):
            if part.startswith("temp"):
                part = f"t-{part[4:]}"
            elif part.startswith("reasoning-"):
                part = f"r-{part[10:]}"
            elif part.startswith("instr-"):
                part = f"i-{part[6:]}"
            if part.startswith("i-"):
                part = re.sub(r"-([0-9a-f]{4})[0-9a-f]{4}$", r"-\1", part)
            parts.append(part)
        flags_tag = f"[{'_'.join(parts)}]"
    return dataset_tag, flags_tag


def compare_reports(
    reports: list[BenchmarkReport],
    include_categories: bool = False,
    include_ci: bool = True,
    *,
    terminal: bool = False,
) -> str:
    """Generate comparison table for multiple reports.

    Args:
        reports: List of benchmark reports to compare
        include_categories: Include per-category breakdown
        include_ci: Include 95% confidence intervals
        terminal: Format category headers as separate terminal rows instead of Markdown
    """
    lines = [
        "# Model Comparison",
        "",
    ]
    datasets = {(r.dataset, r.dataset_sha256) for r in reports}
    if len(datasets) > 1 or (len(reports) > 1 and any(
        not report.dataset or not report.dataset_sha256 for report in reports
    )):
        lines.extend([
            "**Warning:** Results use different or unknown datasets "
            "and are not directly comparable.",
            "",
        ])
    lines.extend(["## Overall Results", ""])

    model_names = _comparison_model_names(reports)
    headers = ["Model", "Pass Rate"]
    if include_ci:
        headers.append("95% CI")
    headers.extend(["Passed", "Failed", "Errors", "Avg Latency", "Dataset", "Flags"])
    rows = []
    for report in sorted(reports, key=lambda r: -r.pass_rate):
        row = [_comparison_name(model_names[report.model_id]), f"{report.pass_rate:.1%}"]
        if include_ci:
            row.append(
                f"[{report.stats.ci_lower:.1%}, {report.stats.ci_upper:.1%}]"
                if report.stats else "-"
            )
        latency = f"{report.avg_latency_ms:.0f}ms"
        if report.concurrency is not None:
            latency += f" ({report.concurrency}x)"
        row.extend([
            str(report.passed),
            str(report.failed),
            str(report.errors),
            latency,
            *_comparison_tags(report),
        ])
        rows.append(row)
    lines.extend(_format_table(headers, rows))

    if include_categories and reports:
        # Get all categories across all reports
        all_categories = set()
        for report in reports:
            for cat in report.categories:
                all_categories.add(cat.name)

        lines.extend([
            "",
            "## Results by Category",
            "",
        ])

        sorted_reports = sorted(reports, key=lambda r: r.display_name)
        tags = [_comparison_tags(report) for report in sorted_reports]
        if terminal:
            headers = ["Category"] + [model_names[report.model_id] for report in sorted_reports]
            extra_headers = [
                [""] + [dataset or "-" for dataset, _ in tags],
                [""] + [flags or "-" for _, flags in tags],
            ]
        else:
            headers = ["Category<br><br>"] + [
                f"{model_names[report.model_id]}<br>{dataset or '-'}<br>{flags or '-'}"
                for report, (dataset, flags) in zip(sorted_reports, tags)
            ]
            extra_headers = None
        rows = []
        for cat_name in sorted(all_categories):
            row = [cat_name]
            for report in sorted_reports:
                cat_stats = next((c for c in report.categories if c.name == cat_name), None)
                if cat_stats:
                    row.append(f"{cat_stats.pass_rate:.0%} ({cat_stats.passed}/{cat_stats.total})")
                else:
                    row.append("-")
            rows.append(row)
        lines.extend(_format_table(headers, rows, extra_headers=extra_headers))

    shortened = [(name, model_id) for model_id, name in model_names.items() if name != model_id]
    if shortened:
        lines.extend(["", "Full model names:", ""])
        lines.extend(f"- `{name}`: `{model_id}`" for name, model_id in shortened)

    return "\n".join(lines)


def aggregate_multiple_runs(result_files: list[Path]) -> StatisticalMetrics:
    """Aggregate results from multiple benchmark runs.

    Useful for calculating statistics across repeated runs of the same model.

    Args:
        result_files: List of paths to result JSON files

    Returns:
        Statistical metrics across all runs
    """
    pass_rates = []
    for path in result_files:
        data = load_results(path)
        pass_rate = data.get("pass_rate", 0.0)
        pass_rates.append(pass_rate)

    return StatisticalMetrics.from_multiple_runs(pass_rates)


def format_statistical_comparison(
    reports: list[BenchmarkReport],
    results_data: Optional[list[dict]] = None,
) -> str:
    """Generate detailed statistical comparison with significance testing.

    Args:
        reports: List of benchmark reports
        results_data: Optional raw results for per-task comparison

    Returns:
        Markdown formatted comparison with statistical analysis
    """
    lines = [
        "# Statistical Analysis",
        "",
        "## Summary Statistics",
        "",
        "| Model | Pass Rate | 95% CI | Std Error |",
        "|-------|-----------|--------|-----------|",
    ]

    for report in sorted(reports, key=lambda r: -r.pass_rate):
        if report.stats:
            se = (
                report.stats.std / math.sqrt(report.stats.n_samples)
                if report.stats.n_samples > 0 else 0
            )
            ci_str = f"[{report.stats.ci_lower:.1%}, {report.stats.ci_upper:.1%}]"
            lines.append(
                f"| {report.display_name} | {report.pass_rate:.1%} | {ci_str} | {se:.3f} |"
            )
        else:
            lines.append(f"| {report.display_name} | {report.pass_rate:.1%} | - | - |")

    # Add note about confidence intervals
    lines.extend([
        "",
        "*95% CI: Wilson score for task proportions; "
        "Student's t for repeated-run means (unestimable from a single run).*",
        "",
    ])

    # If we have raw results, we can do pairwise significance testing
    if results_data and len(results_data) >= 2:
        lines.extend([
            "## Pairwise Comparison",
            "",
            "Differences are considered significant at p < 0.05.",
            "",
        ])

        # Create comparison matrix
        model_ids = [r.display_name for r in sorted(reports, key=lambda r: -r.pass_rate)]
        lines.append("| vs | " + " | ".join(model_ids[1:]) + " |")
        lines.append("|" + "---|" * len(model_ids))

        # Note: Full pairwise testing requires per-task results which may not be available
        lines.extend([
            "",
            "*Pairwise McNemar test requires per-task results aligned across models.*",
        ])

    return "\n".join(lines)


def compare_results_from_dir(results_dir: Path, include_categories: bool = True) -> str:
    """Load all results from a directory and generate comparison."""
    all_results = load_all_results(results_dir)
    if not all_results:
        return "No results found in directory."

    reports = [generate_report(data) for _, data in all_results]
    return compare_reports(reports, include_categories=include_categories)


def print_summary(results: dict):
    """Print a quick summary to console."""
    report = generate_report(results)
    print(f"\n{'='*60}")
    print(f"Model: {report.display_name}")
    print(f"Pass Rate: {report.pass_rate:.1%} ({report.passed}/{report.total_tasks})")
    print(f"Avg Latency: {report.avg_latency_ms:.0f}ms")
    print(f"{'='*60}")

    print("\nBy Category:")
    for cat in report.categories:
        bar = "#" * int(cat.pass_rate * 20)
        print(f"  {cat.name:25} {cat.pass_rate:6.1%} [{bar:20}] ({cat.passed}/{cat.total})")


def main():
    """CLI entry point for comparing results."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Compare quantum katas benchmark results")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory containing result JSON files (default: results)",
    )
    parser.add_argument(
        "--output", "-o",
        help="Output file for comparison report (default: print to stdout)",
    )
    parser.add_argument(
        "--no-categories",
        action="store_true",
        help="Don't include per-category breakdown",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available result files",
    )

    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Results directory '{results_dir}' does not exist", file=sys.stderr)
        sys.exit(1)

    all_results = load_all_results(results_dir)

    if args.list:
        if not all_results:
            print("No results found.")
        else:
            print(f"Found {len(all_results)} result files:\n")
            for path, data in all_results:
                report = generate_report(data)
                print(f"  {path.name}")
                print(f"    Model: {report.display_name}")
                print(
                    f"    Pass Rate: {report.pass_rate:.1%} "
                    f"({report.passed}/{report.total_tasks})"
                )
                print()
        sys.exit(0)

    if not all_results:
        print("No results found in directory.", file=sys.stderr)
        sys.exit(1)

    reports = [generate_report(data) for _, data in all_results]
    comparison = compare_reports(
        reports,
        include_categories=not args.no_categories,
        terminal=not args.output and sys.stdout.isatty(),
    )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(comparison)
        print(f"Comparison saved to: {output_path}")
    else:
        print(comparison)


if __name__ == "__main__":
    main()
