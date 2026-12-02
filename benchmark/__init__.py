"""Quantum Katas Benchmark - Evaluate LLMs on quantum computing tasks."""

from .config import (
    SYSTEM_PROMPT,
    BenchmarkConfig,
    EvaluationConfig,
    ModelConfig,
    PromptConfig,
    ProviderType,
    get_model_config,
    load_models_from_json,
)
from .dataset import Task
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
    compare_reports,
    format_markdown_report,
    generate_report,
    load_all_results,
    load_results,
    mcnemar_test,
    wilson_score_interval,
)
from .runner import (
    BenchmarkResults,
    BenchmarkRunner,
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
    "SYSTEM_PROMPT",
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
    "load_results",
    "load_all_results",
    "compare_reports",
    "wilson_score_interval",
    "mcnemar_test",
]
