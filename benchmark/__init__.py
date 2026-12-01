"""Quantum Katas Benchmark - Evaluate LLMs on quantum computing tasks."""

from .config import (
    SYSTEM_PROMPTS,
    BenchmarkConfig,
    EvaluationConfig,
    ModelConfig,
    PromptConfig,
    PromptStrategy,
    ProviderType,
    RunConfig,
    get_model_config,
    load_models_from_json,
)
from .evaluator import (
    EvaluationResult,
    evaluate_solution,
    extract_code_from_response,
)
from .models import (
    AnthropicProvider,
    GenerationResult,
    GoogleProvider,
    OpenAIProvider,
    Provider,
    QiskitAssistantProvider,
    create_provider,
)
from .reporter import (
    BenchmarkReport,
    CategoryStats,
    StatisticalMetrics,
    aggregate_multiple_runs,
    compare_reports,
    compare_results_from_dir,
    format_markdown_report,
    format_statistical_comparison,
    generate_report,
    load_all_results,
    load_results,
    mcnemar_test,
    pass_at_k,
    print_summary,
    wilson_score_interval,
)
from .runner import (
    BenchmarkResults,
    BenchmarkRunner,
    Task,
    TaskResult,
)

__version__ = "0.1.0"

__all__ = [
    # Config
    "BenchmarkConfig",
    "EvaluationConfig",
    "ModelConfig",
    "ProviderType",
    "PromptConfig",
    "PromptStrategy",
    "RunConfig",
    "SYSTEM_PROMPTS",
    "get_model_config",
    "load_models_from_json",
    # Models
    "Provider",
    "AnthropicProvider",
    "OpenAIProvider",
    "GoogleProvider",
    "QiskitAssistantProvider",
    "GenerationResult",
    "create_provider",
    # Runner
    "BenchmarkRunner",
    "BenchmarkResults",
    "TaskResult",
    "Task",
    # Evaluator
    "EvaluationResult",
    "evaluate_solution",
    "extract_code_from_response",
    # Reporter
    "BenchmarkReport",
    "CategoryStats",
    "StatisticalMetrics",
    "generate_report",
    "format_markdown_report",
    "format_statistical_comparison",
    "print_summary",
    "load_results",
    "load_all_results",
    "compare_reports",
    "compare_results_from_dir",
    "aggregate_multiple_runs",
    "wilson_score_interval",
    "pass_at_k",
    "mcnemar_test",
]
