"""Configuration management for quantum katas benchmark."""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


class ProviderType(Enum):
    """Supported LLM providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"
    LOCAL = "local"
    QISKIT_ASSISTANT = "qiskit_assistant"


@dataclass
class ModelConfig:
    """Configuration for a specific model."""

    provider: ProviderType
    model_id: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.0
    headers: Optional[dict[str, str]] = None
    # Only forwarded to OpenAI-compatible endpoints, and only when set.
    reasoning_effort: Optional[str] = None
    timeout: Optional[float] = None  # per-request timeout in seconds
    extra_body: Optional[dict] = None  # extra request-body fields, e.g. chat_template_kwargs
    concurrency: int = 1  # max in-flight tasks for this model; overridden by --concurrency

    def __post_init__(self):
        """Validate reasoning effort and load the API key from the environment if not provided."""
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in REASONING_EFFORTS
        ):
            raise ValueError(
                f"Invalid reasoning_effort '{self.reasoning_effort}'. "
                f"Valid: {list(REASONING_EFFORTS)}"
            )
        if (
            isinstance(self.concurrency, bool)
            or not isinstance(self.concurrency, int)
            or self.concurrency < 1
        ):
            raise ValueError("concurrency must be an integer of at least 1")
        if self.extra_body is not None:
            reserved = {"model", "temperature", "reasoning_effort", "max_tokens", "messages"}
            if not isinstance(self.extra_body, dict) or reserved.intersection(self.extra_body):
                raise ValueError("extra_body must be an object and cannot override run settings")
        if self.api_key is None:
            env_var_map = {
                ProviderType.ANTHROPIC: "ANTHROPIC_API_KEY",
                ProviderType.OPENAI: "OPENAI_API_KEY",
                ProviderType.GOOGLE: "GOOGLE_API_KEY",
                ProviderType.LOCAL: "LOCAL_API_KEY",
                ProviderType.QISKIT_ASSISTANT: "QISKIT_ASSISTANT_TOKEN",
            }
            env_var = env_var_map.get(self.provider)
            if env_var:
                self.api_key = os.environ.get(env_var)


class PromptStrategy(Enum):
    """Prompting strategies for evaluation."""

    ZERO_SHOT = "zero_shot"
    FEW_SHOT_1 = "few_shot_1"
    FEW_SHOT_3 = "few_shot_3"
    FEW_SHOT_5 = "few_shot_5"
    CHAIN_OF_THOUGHT = "chain_of_thought"


# Default system prompts
SYSTEM_PROMPTS = {
    "default": """You are an expert quantum computing programmer specializing in Qiskit.
Your task is to implement quantum computing functions using Qiskit.
Provide ONLY the Python code implementation, no explanations.
The code should be complete and ready to execute.""",

    "minimal": """Implement the following Qiskit function. Output only Python code.""",

    "detailed": """You are an expert quantum computing programmer with deep knowledge of Qiskit, quantum algorithms, and quantum mechanics.

Your task is to implement quantum computing functions using Qiskit (version 1.0+).

Requirements:
- Use standard Qiskit imports (QuantumCircuit, QuantumRegister, etc.)
- Implement the exact function signature provided
- Return the modified QuantumCircuit
- Use appropriate quantum gates from qiskit.circuit.library if needed

Provide ONLY the Python code implementation, no explanations or markdown.""",

    "chain_of_thought": """You are an expert quantum computing programmer specializing in Qiskit.
Your task is to implement quantum computing functions using Qiskit.

First, briefly think through the quantum operations needed, then provide the implementation.
Format your response as:
THINKING: <your reasoning>
CODE:
```python
<your code>
```""",
}


@dataclass
class PromptConfig:
    """Configuration for prompting strategy."""

    strategy: PromptStrategy = PromptStrategy.ZERO_SHOT
    system_prompt: str = "default"  # key in SYSTEM_PROMPTS or custom string
    few_shot_examples: Optional[list[dict]] = None  # For few-shot, list of {prompt, solution}
    include_imports: bool = False  # Whether to include common imports in prompt
    instructions: Optional[str] = None  # Markdown text appended to the system prompt
    instructions_source: Optional[str] = None  # Display name of the instructions file

    def get_system_prompt(self) -> str:
        """Get the actual system prompt string, including injected instructions."""
        base = SYSTEM_PROMPTS.get(self.system_prompt, self.system_prompt)
        if not self.instructions:
            return base
        source = f" (from {self.instructions_source})" if self.instructions_source else ""
        marker = f"Additional project instructions{source}:"
        return f"{base}\n\n---\n{marker}\n\n{self.instructions.strip()}"


@dataclass
class RunConfig:
    """Configuration for multiple runs and statistical analysis."""

    num_runs: int = 1  # Number of runs per task
    temperatures: list[float] = field(default_factory=lambda: [0.0])  # Temperatures to test
    seed: Optional[int] = None  # Base seed for reproducibility
    aggregate_method: str = "majority"  # How to aggregate: "majority", "any", "all"
    vary_temperature: bool = True


@dataclass
class EvaluationConfig:
    """Configuration for code evaluation."""

    check_syntax: bool = True
    run_tests: bool = True
    timeout_seconds: float = 30.0
    max_retries: int = 3


@dataclass
class BenchmarkConfig:
    """Main benchmark configuration."""

    model: ModelConfig
    dataset_path: Path = field(default_factory=lambda: Path("dataset/qiskit_quantumkatas.jsonl"))
    output_dir: Path = field(default_factory=lambda: Path("results"))
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    runs: RunConfig = field(default_factory=RunConfig)
    checkpoint_interval: int = 10
    task_ids: Optional[list[str]] = None
    categories: Optional[list[str]] = None
    verbose: bool = False
    variant_label: str = ""

    def __post_init__(self):
        """Convert paths if needed."""
        if isinstance(self.dataset_path, str):
            self.dataset_path = Path(self.dataset_path)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)


def model_config_from_dict(data: dict) -> ModelConfig:
    """Create a ModelConfig from a dictionary."""
    if not isinstance(data, dict) or not isinstance(data.get("model_id"), str):
        raise ValueError("Expected a model entry with a nonempty string model_id")
    if not data["model_id"]:
        raise ValueError("Expected a model entry with a nonempty string model_id")
    provider_str = data.get("provider")
    if not isinstance(provider_str, str):
        raise ValueError("Expected provider to be a string")
    try:
        provider = ProviderType(provider_str)
    except ValueError:
        valid = [p.value for p in ProviderType]
        raise ValueError(f"Unknown provider '{provider_str}'. Valid: {valid}") from None

    return ModelConfig(
        provider=provider,
        model_id=data["model_id"],
        api_key=data.get("api_key"),
        base_url=data.get("base_url"),
        max_tokens=data.get("max_tokens", 4096),
        temperature=data.get("temperature", 0.0),
        headers=data.get("headers"),
        reasoning_effort=data.get("reasoning_effort"),
        timeout=data.get("timeout"),
        extra_body=data.get("extra_body"),
        concurrency=data.get("concurrency", 1),
    )


def load_models_from_json(path: str | Path) -> dict[str, ModelConfig]:
    """Load model configurations from one registry file."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object mapping model names to configurations")
    try:
        return {name: model_config_from_dict(entry) for name, entry in data.items()}
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def resolve_models(
    names: list[str], registries: dict[str, dict[str, ModelConfig]],
) -> dict[str, ModelConfig]:
    """Resolve registry keys or model IDs and reject ambiguous matches."""
    selected = {}
    for name in names:
        matches = [
            (source, key, config)
            for source, entries in registries.items()
            for key, config in entries.items()
            if key == name or config.model_id == name
        ]
        if not matches:
            sources = ", ".join(registries) or "models.*.json in the current directory"
            raise ValueError(
                f"Unknown model '{name}' in {sources}. Use --config FILE or --discover."
            )
        if len(matches) > 1:
            choices = "; ".join(
                f"--config {source} --model {key}" for source, key, _ in matches
            )
            raise ValueError(f"Ambiguous model '{name}'. Specify a configuration: {choices}")
        selected[name] = matches[0][2]
    return selected


def find_models(names: list[str]) -> dict[str, ModelConfig]:
    """Find model keys or IDs across registry files in the current directory."""
    registries = {
        str(path): load_models_from_json(path)
        for path in sorted(Path(".").glob("models.*.json"))
    }
    return resolve_models(names, registries)


def get_model_config(model_name: str) -> ModelConfig:
    """Resolve a model by its registry key or exact model ID."""
    return find_models([model_name])[model_name]
