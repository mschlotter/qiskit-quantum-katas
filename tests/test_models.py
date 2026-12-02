"""Tests for provider retry and rate-limit handling."""

import httpx
import openai

from benchmark.config import ModelConfig, ProviderType
from benchmark.models import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RATE_LIMIT_MAX_RETRIES,
    OpenAIProvider,
    is_rate_limit_error,
    is_retryable_error,
)


def _litellm_429_response() -> httpx.Response:
    return httpx.Response(
        429,
        json={
            "error": {
                "message": (
                    "litellm.RateLimitError: RateLimitError: OpenAIException - "
                    "Too many requests\n\nLiteLLM: model group 'qwen3.8-flash-next' "
                    "failed with the error above. No fallback was attempted."
                ),
                "type": "throttling_error",
                "param": None,
                "code": "429",
            }
        },
    )


def _ok_response(model_id: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        },
    )


def _make_provider(monkeypatch, handler) -> OpenAIProvider:
    constructor = openai.OpenAI
    monkeypatch.setenv("LOCAL_API_KEY", "test-only")
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: constructor(
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            max_retries=0,
            **kw,
        ),
    )
    return OpenAIProvider(
        ModelConfig(
            provider=ProviderType.LOCAL,
            model_id="qwen3.8-flash-next",
            base_url="http://localhost:4000/v1",
        )
    )


def test_rate_limit_error_detection():
    msg = (
        "Error code: 429 - {'error': {'message': \"litellm.RateLimitError: "
        "RateLimitError: OpenAIException - Too many requests\", "
        "'type': 'throttling_error', 'code': '429'}}"
    )
    assert is_rate_limit_error(msg)
    assert is_retryable_error(msg)
    assert not is_rate_limit_error("Error code: 500 - internal server error")
    assert is_retryable_error("Error code: 500 - internal server error")


def test_rate_limit_retries_more_than_default_and_recovers(monkeypatch):
    sleeps = []
    monkeypatch.setattr("benchmark.models.time.sleep", sleeps.append)
    monkeypatch.setattr("benchmark.models.random.uniform", lambda a, b: 1.0)

    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        # Fail more times than DEFAULT_MAX_RETRIES, but within DEFAULT_RATE_LIMIT_MAX_RETRIES
        if attempts <= DEFAULT_MAX_RETRIES + 2:
            return _litellm_429_response()
        return _ok_response("qwen3.8-flash-next")

    provider = _make_provider(monkeypatch, handler)
    result = provider.generate("hello")

    assert result.error is None
    assert result.content == "ok"
    assert result.retries == DEFAULT_MAX_RETRIES + 2
    assert len(sleeps) == DEFAULT_MAX_RETRIES + 2
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_rate_limit_stops_after_rate_limit_max_retries(monkeypatch):
    sleeps = []
    monkeypatch.setattr("benchmark.models.time.sleep", sleeps.append)
    monkeypatch.setattr("benchmark.models.random.uniform", lambda a, b: 1.0)

    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        return _litellm_429_response()

    provider = _make_provider(monkeypatch, handler)
    result = provider.generate("hello")

    assert result.error is not None
    assert "429" in result.error
    assert result.retries == DEFAULT_RATE_LIMIT_MAX_RETRIES
    assert attempts == DEFAULT_RATE_LIMIT_MAX_RETRIES + 1
    assert len(sleeps) == DEFAULT_RATE_LIMIT_MAX_RETRIES
    assert max(sleeps) <= provider.max_retry_delay


def test_non_rate_limit_retryable_error_uses_default_max_retries(monkeypatch):
    sleeps = []
    monkeypatch.setattr("benchmark.models.time.sleep", sleeps.append)
    monkeypatch.setattr("benchmark.models.random.uniform", lambda a, b: 1.0)

    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": {"message": "internal server error"}})

    provider = _make_provider(monkeypatch, handler)
    result = provider.generate("hello")

    assert result.error is not None
    assert result.retries == DEFAULT_MAX_RETRIES
    assert attempts == DEFAULT_MAX_RETRIES + 1
    assert len(sleeps) == DEFAULT_MAX_RETRIES
