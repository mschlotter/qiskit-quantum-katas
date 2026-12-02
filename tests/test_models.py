"""Tests for provider retry, rate-limit, and streaming handling."""

import json

import httpx
import openai

from benchmark.config import ModelConfig, ProviderType
from benchmark.models import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RATE_LIMIT_MAX_RETRIES,
    OpenAIProvider,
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


def _ok_response(model_id: str, parts: tuple[str, ...] = ("ok",), usage: dict | None = None):
    chunks = [
        {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
        }
        for part in parts
    ]
    chunks.append({
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    if usage is not None:
        chunks.append({
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_id,
            "choices": [],
            "usage": usage,
        })
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})


def _make_provider(monkeypatch, handler) -> OpenAIProvider:
    constructor = openai.OpenAI
    monkeypatch.setenv("LOCAL_API_KEY", "test-only")
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: constructor(
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            **{**kw, "max_retries": 0},
        ),
    )
    return OpenAIProvider(
        ModelConfig(
            provider=ProviderType.LOCAL,
            model_id="qwen3.8-flash-next",
            base_url="http://localhost:4000/v1",
        )
    )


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


def test_streaming_assembles_chunks_and_usage(monkeypatch):
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _ok_response(
            "qwen3.8-flash-next",
            parts=("def f():\n", "    return 1"),
            usage={
                "prompt_tokens": 12,
                "completion_tokens": 34,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        )

    provider = _make_provider(monkeypatch, handler)
    result = provider.generate("hello")

    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert result.error is None
    assert result.content == "def f():\n    return 1"
    assert result.finish_reason == "stop"
    assert result.input_tokens == 12
    assert result.output_tokens == 34
    assert result.reasoning_tokens == 20


def test_mid_stream_drop_retries_and_recovers(monkeypatch):
    sleeps = []
    monkeypatch.setattr("benchmark.models.time.sleep", sleeps.append)
    monkeypatch.setattr("benchmark.models.random.uniform", lambda a, b: 1.0)

    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError(
                "peer closed connection without sending complete message body "
                "(incomplete chunked read)"
            )
        return _ok_response("qwen3.8-flash-next", parts=("clean", " output"))

    provider = _make_provider(monkeypatch, handler)
    result = provider.generate("hello")

    assert result.error is None
    assert result.content == "clean output"
    assert result.retries == 1
    assert sleeps == [1.0]
    assert max(sleeps) <= provider.max_retry_delay


