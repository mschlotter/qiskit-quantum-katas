import hashlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from benchmark import runner
from benchmark.config import ModelConfig, PromptConfig, ProviderType, model_config_from_dict
from benchmark.endpoints import normalize_base_url
from benchmark.models import OpenAIProvider
from benchmark.reporter import generate_report
from benchmark.variants import (
    Instructions,
    Variant,
    apply_variant,
    build_variants,
    load_instructions,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.100.8.1", "http://10.100.8.1:4000/v1"),
        ("10.100.8.1:4100", "http://10.100.8.1:4100/v1"),
        ("http://10.100.8.1:4000/v1/", "http://10.100.8.1:4000/v1"),
        ("https://llm.example.com", "https://llm.example.com/v1"),
        ("[::1]", "http://[::1]:4000/v1"),
    ],
)
def test_normalize_base_url(value, expected):
    assert normalize_base_url(value) == expected


def test_variant_cross_product_and_config_precedence(tmp_path):
    path = tmp_path / "AGENTS.md"
    path.write_text("Use Qiskit 2.x.", encoding="utf-8")
    instruction = load_instructions([str(path)])[0]
    original_model = ModelConfig(
        provider=ProviderType.LITELLM,
        model_id="local-model",
        temperature=0.6,
        reasoning_effort="medium",
    )
    original_prompt = PromptConfig(system_prompt="default")
    variants = build_variants(
        temperatures=[0.1, 0.2],
        reasoning_efforts=["low", "high"],
        instructions=[Instructions("none"), instruction],
        system_prompts=["default", "minimal"],
    )

    assert len(variants) == 16
    assert variants[0].label == "temp0.1_reasoning-low_instr-none_sys-default"
    modified_model, modified_prompt = apply_variant(
        original_model,
        original_prompt,
        Variant(temperature=0.2, reasoning_effort="high", instructions=instruction),
    )

    assert modified_model.temperature == 0.2
    assert modified_model.reasoning_effort == "high"
    assert original_model.temperature == 0.6
    assert original_model.reasoning_effort == "medium"
    assert (
        "Additional project instructions (from AGENTS.md)"
        in modified_prompt.get_system_prompt()
    )
    assert "Use Qiskit 2.x." in modified_prompt.get_system_prompt()


def test_instruction_file_errors(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_instructions([str(tmp_path / "missing.md")])

    empty = tmp_path / "empty.md"
    empty.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_instructions([str(empty)])


def test_model_config_accepts_and_validates_reasoning_effort():
    config = model_config_from_dict({
        "provider": "litellm",
        "model_id": "local-model",
        "reasoning_effort": "medium",
        "timeout": 900,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    })
    assert config.reasoning_effort == "medium"
    assert config.timeout == 900
    assert config.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    with pytest.raises(ValueError, match="Invalid reasoning_effort"):
        model_config_from_dict({
            "provider": "litellm",
            "model_id": "local-model",
            "reasoning_effort": "extreme",
        })


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, set()),
        (
            {
                "reasoning_effort": "high",
                "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
                "timeout": 900,
            },
            {"reasoning_effort", "extra_body", "timeout"},
        ),
    ],
)
def test_openai_provider_forwards_only_configured_optional_settings(monkeypatch, options, expected):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="answer"),
                    finish_reason="stop",
                )],
                usage=SimpleNamespace(
                    prompt_tokens=4,
                    completion_tokens=5,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
                ),
            )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    config = ModelConfig(
        provider=ProviderType.LITELLM,
        model_id="local-model",
        **options,
    )
    result = OpenAIProvider(config).generate("prompt")

    assert result.error is None
    assert result.reasoning_tokens == 2
    assert result.finish_reason == "stop"
    assert {"reasoning_effort", "extra_body", "timeout"} & captured.keys() == expected


ROOT = Path(__file__).resolve().parents[1]


def mock_completions(monkeypatch, handler):
    constructor = openai.OpenAI
    monkeypatch.setenv("LITELLM_API_KEY", "test-only")
    monkeypatch.setattr(
        openai, "OpenAI",
        lambda **kw: constructor(http_client=httpx.Client(transport=httpx.MockTransport(handler)),
                                 max_retries=0, **kw),
    )


def completion(body, content):
    return httpx.Response(200, json={
        "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    })


def test_spark_wire_requests_grading_and_model_boundaries(monkeypatch, tmp_path):
    with (ROOT / "dataset/qiskit_quantumkatas.jsonl").open(encoding="utf-8") as data:
        task = json.loads(next(data))
    instructions = tmp_path / "AGENTS.md"
    instructions.write_bytes(b"Use Qiskit circuits.\r\n")
    output = tmp_path / "results"
    requests = []
    rendezvous = threading.Barrier(2)
    boundary = []
    models = ["gemma-4-31b", "qwen3.8-flash-next"]

    def handle(request):
        body = json.loads(request.content)
        requests.append((str(request.url), body, request.extensions["timeout"]["read"]))
        if body["max_tokens"] == 1:
            if body["model"] == models[1]:
                boundary.extend(output.glob("*.json"))
        else:
            # A serial scheduler cannot pass this barrier. Transport is entirely in memory.
            rendezvous.wait(timeout=10)
        return completion(body, task["canonical_solution"])

    mock_completions(monkeypatch, handle)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--config", str(ROOT / "models.spark.json"), "--model", *models,
        "--task-ids", task["task_id"], "--dataset", str(ROOT / "dataset/qiskit_quantumkatas.jsonl"),
        "--temperature", "0.15", "0.85", "--instructions", str(instructions), "--num-runs", "2",
        "--concurrency", "2", "--host", "192.0.2.1:4100", "--load-timeout", "901",
        "--timeout", "620", "--output", str(output), "--quiet",
    ])
    runner.main()

    assert len(boundary) == 2  # both first-model variants finished grading and writing
    assert [body["model"] for _, body, _ in requests] == [m for m in models for _ in range(5)]
    assert {url for url, _, _ in requests} == {"http://192.0.2.1:4100/v1/chat/completions"}
    for model in models:
        calls = [(body, timeout) for _, body, timeout in requests if body["model"] == model]
        assert calls[0][0]["max_tokens"] == 1 and calls[0][1] == 901
        assert sorted(body["temperature"] for body, _ in calls[1:]) == [0.15, 0.15, 0.85, 0.85]
        for body, timeout in calls[1:]:
            assert timeout == 620 and body["reasoning_effort"] == "medium"
            system, user = body["messages"]
            assert system["role"] == "system" and system["content"].endswith("Use Qiskit circuits.")
            assert user == {"role": "user", "content": task["prompt"]}

    results = [json.loads(p.read_bytes()) for p in output.glob("*.json")]
    assert len(results) == 4
    for result in results:
        assert result["total_tasks"] == result["passed_tasks"] == 1
        settings = result["run_settings"]
        expected_digest = hashlib.sha256(instructions.read_bytes()).hexdigest()
        assert settings["instructions_sha256"] == expected_digest
        assert settings["variant"] in generate_report(result).display_name


def test_discovery_does_not_select_hosted_models(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models.json").write_text(json.dumps({
        "paid-hosted-model": {"provider": "openai", "model_id": "hosted"},
    }))
    monkeypatch.setattr(runner, "discover_models", lambda *_: ["local", "extract", "skip"])
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--discover", "--exclude", "skip", "--all", "--dry-run",
        "--dataset", str(ROOT / "dataset/qiskit_quantumkatas.jsonl"),
        "--task-ids", "BasicGates/1.1",
    ])
    runner.main()
    text = capsys.readouterr().out
    assert "Models (sequential): local\n" in text
    assert "Planned API requests: 2\n" in text
    assert "hosted" not in text and "reasoning_effort=medium" in text


def test_rejected_effort_fails_variant_not_entire_batch(monkeypatch, tmp_path):
    efforts = []

    def handle(request):
        body = json.loads(request.content)
        if body["max_tokens"] != 1:
            efforts.append(body.get("reasoning_effort"))
        if body.get("reasoning_effort") == "high":
            return httpx.Response(400, json={"error": {"message": "Unsupported reasoning effort"}})
        return completion(body, "invalid Python !")

    mock_completions(monkeypatch, handle)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--config", str(ROOT / "models.spark.json"),
        "--model", "qwen3.8-flash-next",
        "--dataset", str(ROOT / "dataset/qiskit_quantumkatas.jsonl"),
        "--task-ids", "BasicGates/1.1",
        "--reasoning-effort", "high", "xhigh", "--output", str(tmp_path), "--quiet",
    ])
    with pytest.raises(SystemExit) as failure:
        runner.main()
    assert failure.value.code == 1
    assert efforts == ["high", "xhigh"]
    assert len(list(tmp_path.glob("checkpoint_*reasoning-high.json"))) == 1
    result, = tmp_path.glob("qwen3.8-flash-next__reasoning-xhigh_*.json")
    assert json.loads(result.read_bytes())["completed_tasks"] == 1
