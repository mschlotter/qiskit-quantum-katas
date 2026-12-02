"""LLM provider implementations for quantum katas benchmark."""

import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from .config import ModelConfig, ProviderType
from .endpoints import local_base_url

# Identifier for requests from this benchmark
USER_AGENT = "quantum-katas-benchmark/0.1.0"
X_CALLER = "quantum-katas-benchmark"

# Retry configuration
DEFAULT_MAX_RETRIES = 3
DEFAULT_RATE_LIMIT_MAX_RETRIES = 8
DEFAULT_RETRY_DELAY = 1.0  # seconds
DEFAULT_RETRY_MULTIPLIER = 2.0  # exponential backoff multiplier
DEFAULT_MAX_RETRY_DELAY = 60.0  # seconds


def resolve_header_value(value: str) -> str:
    """Resolve header value, substituting environment variables.

    If the value matches an environment variable name, return the env var value.
    This allows configs like {"API_KEY": "LOCAL_API_KEY"} to resolve to the actual key.
    """
    env_value = os.environ.get(value)
    if env_value:
        return env_value
    return value


RATE_LIMIT_ERROR_PATTERNS = [
    "rate limit",
    "rate_limit",
    "ratelimit",
    "429",
    "too many requests",
    "throttling",
]

# Error patterns that trigger retries
RETRYABLE_ERROR_PATTERNS = [
    *RATE_LIMIT_ERROR_PATTERNS,
    "overloaded",
    "capacity",
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "timeout",
    "timed out",
    "connection error",
    "connection reset",
    "incomplete chunked read",
    "peer closed connection",
]


def is_rate_limit_error(error: str) -> bool:
    """Check if an error message indicates rate limiting / throttling (HTTP 429)."""
    error_lower = error.lower()
    return any(pattern in error_lower for pattern in RATE_LIMIT_ERROR_PATTERNS)


def is_retryable_error(error: str) -> bool:
    """Check if an error message indicates a retryable condition."""
    error_lower = error.lower()
    return any(pattern in error_lower for pattern in RETRYABLE_ERROR_PATTERNS)


@dataclass
class GenerationResult:
    """Result from an LLM generation."""

    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model_id: str
    error: Optional[str] = None
    retries: int = 0
    reasoning_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


class Provider(ABC):
    """Abstract base class for LLM providers."""

    # ModelConfig fields this provider actually sends; the runner records and warns
    # about set-but-unsupported fields instead of silently dropping them.
    supported_settings: frozenset[str] = frozenset({"temperature", "max_tokens"})

    def __init__(
        self,
        config: ModelConfig,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_multiplier: float = DEFAULT_RETRY_MULTIPLIER,
        rate_limit_max_retries: int = DEFAULT_RATE_LIMIT_MAX_RETRIES,
        max_retry_delay: float = DEFAULT_MAX_RETRY_DELAY,
    ):
        self.config = config
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.retry_multiplier = retry_multiplier
        self.rate_limit_max_retries = max(max_retries, rate_limit_max_retries)
        self.max_retry_delay = max_retry_delay

    @abstractmethod
    def _generate_impl(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        """Implementation of generate - subclasses override this."""
        pass

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        """Generate a response with automatic retries for transient errors."""
        last_result = None
        delay = self.retry_delay
        attempt = 0

        while True:
            result = self._generate_impl(prompt, system_prompt)
            result.retries = attempt

            if not result.error or not is_retryable_error(result.error):
                return result

            last_result = result
            limit = (
                self.rate_limit_max_retries
                if is_rate_limit_error(result.error)
                else self.max_retries
            )
            if attempt >= limit:
                return last_result

            sleep_for = min(self.max_retry_delay, delay) * random.uniform(0.5, 1.5)
            time.sleep(sleep_for)
            delay = min(self.max_retry_delay, delay * self.retry_multiplier)
            attempt += 1

    @property
    def name(self) -> str:
        """Provider name for display."""
        return f"{self.config.provider.value}:{self.config.model_id}"


def _build_headers(config: ModelConfig) -> dict[str, str]:
    """Merge default benchmark headers with any custom headers from config."""
    headers = {
        "User-Agent": USER_AGENT,
        "X-Caller": X_CALLER,
    }
    if config.headers:
        headers.update({k: resolve_header_value(v) for k, v in config.headers.items()})
    return headers


class AnthropicProvider(Provider):
    """Anthropic Claude provider."""

    supported_settings = Provider.supported_settings | {"timeout"}

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")

        kwargs: dict = {
            "api_key": config.api_key,
            "default_headers": _build_headers(config),
            "max_retries": 0,
        }
        if config.timeout is not None:
            kwargs["timeout"] = config.timeout

        self.client = Anthropic(**kwargs)

    def _generate_impl(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        start_time = time.time()
        error = None
        content = ""
        input_tokens = 0
        output_tokens = 0

        try:
            kwargs = {
                "model": self.config.model_id,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system_prompt:
                kwargs["system"] = system_prompt

            response = self.client.messages.create(**kwargs)
            content = response.content[0].text
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
        except Exception as e:
            error = str(e)

        latency_ms = (time.time() - start_time) * 1000
        return GenerationResult(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            error=error,
        )


class OpenAIProvider(Provider):
    """OpenAI Chat Completions client."""

    supported_settings = Provider.supported_settings | {"reasoning_effort", "extra_body", "timeout"}

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")

        kwargs = {
            "api_key": config.api_key,
            "default_headers": _build_headers(config),
            "max_retries": 0,
        }
        if config.provider == ProviderType.LOCAL:
            kwargs["api_key"] = config.api_key or "local-no-key"
            kwargs["base_url"] = local_base_url(config.base_url)
        elif config.base_url:
            kwargs["base_url"] = config.base_url

        self.client = OpenAI(**kwargs)

    def _generate_impl(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        start_time = time.time()
        error = None
        content = ""
        input_tokens = 0
        output_tokens = 0
        reasoning_tokens = None
        finish_reason = None

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            request = {
                "model": self.config.model_id,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if self.config.reasoning_effort:
                request["reasoning_effort"] = self.config.reasoning_effort
            if self.config.extra_body:
                request["extra_body"] = self.config.extra_body
            if self.config.timeout:
                request["timeout"] = self.config.timeout

            response = self.client.chat.completions.create(**request)
            if hasattr(response, "choices"):
                content = response.choices[0].message.content or ""
                finish_reason = response.choices[0].finish_reason
                if response.usage:
                    input_tokens = response.usage.prompt_tokens or 0
                    output_tokens = response.usage.completion_tokens or 0
                    details = getattr(response.usage, "completion_tokens_details", None)
                    reasoning_tokens = getattr(details, "reasoning_tokens", None)
            else:
                content_parts: list[str] = []
                try:
                    for chunk in response:
                        if chunk.choices:
                            choice = chunk.choices[0]
                            delta = getattr(choice, "delta", None)
                            if delta and delta.content:
                                content_parts.append(delta.content)
                            if choice.finish_reason is not None:
                                finish_reason = choice.finish_reason
                        if chunk.usage:
                            input_tokens = chunk.usage.prompt_tokens or 0
                            output_tokens = chunk.usage.completion_tokens or 0
                            details = getattr(chunk.usage, "completion_tokens_details", None)
                            if details is not None:
                                reasoning_tokens = getattr(details, "reasoning_tokens", None)
                finally:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
                content = "".join(content_parts)
        except Exception as e:
            error = str(e)

        latency_ms = (time.time() - start_time) * 1000
        return GenerationResult(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            error=error,
            reasoning_tokens=reasoning_tokens,
            finish_reason=finish_reason,
        )


class GoogleProvider(Provider):
    """Google Gemini provider."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai package required: pip install google-generativeai"
            )

        genai.configure(api_key=config.api_key)
        self.genai = genai
        self.model = genai.GenerativeModel(config.model_id)

    def _generate_impl(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        start_time = time.time()
        error = None
        content = ""
        input_tokens = 0
        output_tokens = 0

        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"

            generation_config = self.genai.GenerationConfig(
                max_output_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )

            response = self.model.generate_content(
                full_prompt,
                generation_config=generation_config,
            )
            content = response.text
            if response.usage_metadata:
                input_tokens = response.usage_metadata.prompt_token_count
                output_tokens = response.usage_metadata.candidates_token_count
        except Exception as e:
            error = str(e)

        latency_ms = (time.time() - start_time) * 1000
        return GenerationResult(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            error=error,
        )


class QiskitAssistantProvider(Provider):
    """IBM Qiskit Code Assistant provider."""

    supported_settings = Provider.supported_settings | {"timeout"}

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        try:
            import requests
        except ImportError:
            raise ImportError("requests package required: pip install requests")

        self.requests = requests
        self.base_url = config.base_url or "https://qiskit-code-assistant.quantum.ibm.com"

    def _generate_impl(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        start_time = time.time()
        error = None
        content = ""
        input_tokens = 0
        output_tokens = 0

        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"

            response = self.requests.post(
                f"{self.base_url}/v1/completions",
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                    **_build_headers(self.config),
                },
                json={
                    "prompt": full_prompt,
                    "model": self.config.model_id,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                },
                timeout=self.config.timeout or 120,
            )
            response.raise_for_status()
            data = response.json()

            if "choices" in data and data["choices"]:
                content = data["choices"][0].get("text", "")
            if "usage" in data:
                input_tokens = data["usage"].get("prompt_tokens", 0)
                output_tokens = data["usage"].get("completion_tokens", 0)
        except Exception as e:
            error = str(e)

        latency_ms = (time.time() - start_time) * 1000
        return GenerationResult(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            model_id=self.config.model_id,
            error=error,
        )


def create_provider(config: ModelConfig) -> Provider:
    """Create a provider instance from configuration."""
    provider_map = {
        ProviderType.ANTHROPIC: AnthropicProvider,
        ProviderType.OPENAI: OpenAIProvider,
        ProviderType.GOOGLE: GoogleProvider,
        ProviderType.LOCAL: OpenAIProvider,
        ProviderType.QISKIT_ASSISTANT: QiskitAssistantProvider,
    }

    provider_class = provider_map.get(config.provider)
    if not provider_class:
        raise ValueError(f"Unsupported provider: {config.provider}")

    return provider_class(config)
