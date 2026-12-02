import hashlib
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from benchmark import runner
from benchmark.config import (
    ModelConfig,
    PromptConfig,
    ProviderType,
    find_models,
    model_config_from_dict,
    resolve_models,
)
from benchmark.endpoints import local_base_url, normalize_base_url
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


def test_local_base_url_uses_environment(monkeypatch):
    monkeypatch.setenv("LOCAL_BASE_URL", "http://192.0.2.1:8000/v1")
    assert local_base_url() == "http://192.0.2.1:8000/v1"
    assert local_base_url("192.0.2.2:9000") == "http://192.0.2.2:9000/v1"


def test_variant_cross_product_and_config_precedence(tmp_path):
    path = tmp_path / "AGENTS.md"
    path.write_text("Use Qiskit 2.x.", encoding="utf-8")
    instruction = load_instructions([str(path)])[0]
    original_model = ModelConfig(
        provider=ProviderType.LOCAL,
        model_id="local-model",
        temperature=0.6,
        reasoning_effort="medium",
    )
    original_prompt = PromptConfig()
    variants = build_variants(
        temperatures=[0.1, 0.2],
        reasoning_efforts=["low", "high"],
        instructions=[Instructions("none"), instruction],
    )

    assert len(variants) == 8
    assert variants[0].label == "temp0.1_reasoning-low_instr-none"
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
        "provider": "local",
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
            "provider": "local",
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
        provider=ProviderType.LOCAL,
        model_id="local-model",
        **options,
    )
    result = OpenAIProvider(config).generate("prompt")

    assert result.error is None
    assert result.reasoning_tokens == 2
    assert result.finish_reason == "stop"
    assert {"reasoning_effort", "extra_body", "timeout"} & captured.keys() == expected


def test_local_provider_uses_common_endpoint_environment(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    monkeypatch.setenv("LOCAL_API_KEY", "local-test-key")
    monkeypatch.setenv("LOCAL_BASE_URL", "http://192.0.2.1:8000/v1")
    OpenAIProvider(ModelConfig(ProviderType.LOCAL, "local-model"))
    assert captured["api_key"] == "local-test-key"
    assert captured["base_url"] == "http://192.0.2.1:8000/v1"


ROOT = Path(__file__).resolve().parents[1]


def mock_completions(monkeypatch, handler):
    constructor = openai.OpenAI
    monkeypatch.setenv("LOCAL_API_KEY", "test-only")
    monkeypatch.setattr(
        openai, "OpenAI",
        lambda **kw: constructor(
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            **{**kw, "max_retries": 0},
        ),
    )


def completion(body, content):
    return httpx.Response(200, json={
        "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    })


@pytest.mark.parametrize(
    ("instruction_file", "expected_name"),
    [("AGENTS.md", "AGENTS"), ("quantum guide.md", "quantum-guide")],
)
def test_spark_wire_requests_grading_and_model_boundaries(
    monkeypatch, tmp_path, instruction_file, expected_name
):
    with (ROOT / "dataset/qiskit_quantumkatas.jsonl").open(encoding="utf-8") as data:
        task = json.loads(next(data))
    instructions = tmp_path / instruction_file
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
                    boundary.extend(output.glob(f"{models[0]}__*.json"))
        else:
            # A serial scheduler cannot pass this barrier. Transport is entirely in memory.
            rendezvous.wait(timeout=10)
        return completion(body, task["canonical_solution"])

    mock_completions(monkeypatch, handle)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--config", str(ROOT / "models.spark.json"), "--model", *models,
        "--task-ids", task["task_id"], "--dataset", str(ROOT / "dataset/qiskit_quantumkatas.jsonl"),
        "--temperature", "0.15", "0.85", "--instructions", str(instructions), "--num-runs", "2",
        "--concurrency", "2", "--base-url", "192.0.2.1:4100", "--load-timeout", "901",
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

    results = [
        json.loads(p.read_bytes()) for p in output.glob("*.json")
        if not p.name.startswith("checkpoint_")
    ]
    assert len(results) == 4
    expected_digest = hashlib.sha256(instructions.read_bytes()).hexdigest()
    for model in models:
        for temperature in ("0.15", "0.85"):
            assert len(list(output.glob(
                f"{model}__t-{temperature}_r-medium_i-{expected_name}-{expected_digest[:4]}"
                "_????????_??????.json"
            ))) == 1
    for result in results:
        assert result["total_tasks"] == result["passed_tasks"] == 1
        settings = result["run_settings"]
        assert settings["instructions_sha256"] == expected_digest
        assert settings["variant"] in generate_report(result).display_name


def _concurrency_run(monkeypatch, tmp_path, registry_entry, extra_args, handle):
    dataset = ROOT / "dataset/qiskit_quantumkatas.jsonl"
    with dataset.open(encoding="utf-8") as data:
        tasks = [json.loads(line) for line, _ in zip(data, range(3))]
    registry = tmp_path / "models.test.json"
    registry.write_text(json.dumps({"m": {"provider": "local", "model_id": "m", **registry_entry}}))
    mock_completions(monkeypatch, lambda request: handle(json.loads(request.content), tasks))
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "-c", str(registry), "-m", "m", "--dataset", str(dataset),
        "--task-ids", *(task["task_id"] for task in tasks), "-o", str(tmp_path / "out"),
        "--quiet", "--base-url", "192.0.2.1", *extra_args,
    ])
    runner.main()
    return tasks


def test_model_concurrency_parallelizes_tasks_under_shared_cap(monkeypatch, tmp_path):
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "seen": 0}
    rendezvous = threading.Barrier(3)

    def handle(body, tasks):
        if body["max_tokens"] == 1:
            return completion(body, "OK")
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["seen"] += 1
            first_wave = state["seen"] <= 3
        if first_wave:
            rendezvous.wait(timeout=10)  # only reachable if three tasks are in flight
        with lock:
            state["active"] -= 1
        prompt = body["messages"][-1]["content"]
        task = next(task for task in tasks if task["prompt"] == prompt)
        return completion(body, task["canonical_solution"])

    # Registry concurrency (3) applies without -x; two variants share the same cap.
    tasks = _concurrency_run(
        monkeypatch, tmp_path, {"concurrency": 3}, ["-t", "0.1", "0.2"], handle
    )

    assert state == {"active": 0, "peak": 3, "seen": 6}
    results = [json.loads(path.read_text()) for path in (tmp_path / "out").glob("m__*.json")]
    assert len(results) == 2
    for result in results:
        assert result["passed_tasks"] == 3 and result["run_settings"]["concurrency"] == 3
        assert [r["task_id"] for r in result["results"]] == [t["task_id"] for t in tasks]


def test_cli_concurrency_overrides_registry_and_stops_on_error(monkeypatch, tmp_path, capsys):
    calls = []

    def handle(body, tasks):
        if body["max_tokens"] == 1:
            return completion(body, "OK")
        calls.append(body)
        return httpx.Response(400, json={"error": {"message": "bad effort"}})

    with pytest.raises(SystemExit):
        _concurrency_run(monkeypatch, tmp_path, {"concurrency": 3}, ["-x", "1"], handle)

    assert len(calls) == 1  # -x 1 wins over the registry; pending tasks are cancelled
    assert "generation failed" in capsys.readouterr().err
    assert [p.name for p in (tmp_path / "out").glob("*.json")] == ["checkpoint_m.json"]


def test_result_names_preserve_existing_files_on_same_second(monkeypatch, tmp_path):
    class Clock:
        now_value = datetime(2026, 12, 1, 12, 0, 0)

        @classmethod
        def now(cls):
            return cls.now_value

    def advance_clock(_seconds):
        Clock.now_value = datetime(2026, 12, 1, 12, 0, 1)

    monkeypatch.setattr(runner, "datetime", Clock)
    monkeypatch.setattr(runner.time, "sleep", advance_clock)
    model = ModelConfig(ProviderType.LOCAL, "model", temperature=0.25)
    first = runner.BenchmarkResults("model", "local", 0, 0, 0, 0, 0, [], "start")
    second = runner.BenchmarkResults("model", "local", 1, 0, 0, 0, 0, [], "start")

    first_path = runner._save_result(first, tmp_path, "model", model)
    second_path = runner._save_result(second, tmp_path, "model", model)

    assert first_path.name == "model__t-0.25_r-none_i-none_20261201_120000.json"
    assert second_path.name == "model__t-0.25_r-none_i-none_20261201_120001.json"
    assert json.loads(first_path.read_text())["total_tasks"] == 0
    assert json.loads(second_path.read_text())["total_tasks"] == 1


def test_discovery_does_not_select_hosted_models(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models.cloud.json").write_text(json.dumps({
        "paid-hosted-model": {"provider": "openai", "model_id": "hosted"},
    }))
    discovered_at = []

    def discover(url, api_key):
        discovered_at.append((url, api_key))
        return ["local", "extract", "skip"]

    monkeypatch.setenv("LOCAL_BASE_URL", "http://192.0.2.1:8000/v1")
    monkeypatch.setenv("LOCAL_API_KEY", "local-test-key")
    monkeypatch.setattr(runner, "discover_models", discover)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--discover", "--exclude", "skip", "--all", "--dry-run",
        "--dataset", str(ROOT / "dataset/qiskit_quantumkatas.jsonl"),
        "--task-ids", "BasicGates/1.1",
    ])
    runner.main()
    text = capsys.readouterr().out
    assert discovered_at == [("http://192.0.2.1:8000/v1", "local-test-key")]
    assert "Models (sequential): local, extract\n" in text
    assert "Planned API requests: 4\n" in text
    assert "hosted" not in text and "reasoning_effort=None" in text


def test_model_id_lookup_and_ambiguity():
    cloud = ModelConfig(ProviderType.ANTHROPIC, "claude-sonnet-4-6")
    local = ModelConfig(ProviderType.LOCAL, "local-model")
    assert resolve_models(
        ["claude-sonnet-4-6"], {"models.cloud.json": {"sonnet": cloud}}
    ) == {"claude-sonnet-4-6": cloud}
    with pytest.raises(ValueError, match="Ambiguous model.*--config models.cloud.json"):
        resolve_models(
            ["claude-sonnet-4-6"],
            {
                "models.cloud.json": {"sonnet": cloud},
                "models.custom.json": {"local-alias": cloud, "local": local},
            },
        )


def test_model_lookup_scans_named_registry_files(monkeypatch, tmp_path):
    registry = tmp_path / "models.custom.json"
    registry.write_text(json.dumps({
        "alias": {"provider": "local", "model_id": "server/model"},
    }))
    monkeypatch.chdir(tmp_path)
    assert find_models(["server/model"])["server/model"].provider is ProviderType.LOCAL


def test_list_models_requires_registry_without_config(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qk-benchmark", "--list-models"])
    with pytest.raises(SystemExit) as failure:
        runner.main()
    assert failure.value.code == 2


def test_model_id_cli_lookup_uses_cloud_registry(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--model", "claude-sonnet-4-6",
        "--task-ids", "BasicGates/1.1", "--dry-run", "--output", str(tmp_path),
    ])
    runner.main()
    text = capsys.readouterr().out
    assert "claude-sonnet-4-6: anthropic/claude-sonnet-4-6" in text
    assert "Planned API requests: 1" in text


def test_local_model_cli_lookup_uses_shared_endpoint(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("LOCAL_BASE_URL", "http://192.0.2.1:8000/v1")
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "--model", "qwen3.8-flash-next",
        "--task-ids", "BasicGates/1.1", "--dry-run", "--output", str(tmp_path),
    ])
    runner.main()
    text = capsys.readouterr().out
    assert "base_url=http://192.0.2.1:8000/v1" in text
    assert "reasoning_effort=medium" in text


def test_list_models_loads_explicit_custom_config(monkeypatch, capsys, tmp_path):
    registry = tmp_path / "custom.json"
    registry.write_text(json.dumps({
        "test-model": {"provider": "local", "model_id": "test/model"},
    }))
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "-l", "-c", str(registry),
    ])
    runner.main()
    assert "test-model: local/test/model" in capsys.readouterr().out


def test_benchmark_short_options(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "qk-benchmark", "-c", "models.spark.json", "-m", "qwen3.8-flash-next",
        "-t", "0.3", "-r", "medium", "-i", "none", "-x", "2", "-o", str(tmp_path),
        "--task-ids", "BasicGates/1.1", "--dry-run",
    ])
    runner.main()

    text = capsys.readouterr().out
    assert "concurrency=2" in text
    assert "temperature=0.3, reasoning_effort=medium" in text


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
    result, = tmp_path.glob("qwen3.8-flash-next__t-0.6_r-xhigh_i-none_????????_??????.json")
    assert json.loads(result.read_bytes())["completed_tasks"] == 1


def test_resume_from_checkpoint_skips_completed_tasks(monkeypatch, tmp_path):
    seen_prompts = []
    fail_second = True

    def handle(body, tasks):
        if body["max_tokens"] == 1:
            return completion(body, "OK")
        prompt = body["messages"][-1]["content"]
        seen_prompts.append(prompt)
        task = next(task for task in tasks if task["prompt"] == prompt)
        if fail_second and task["task_id"] == tasks[1]["task_id"]:
            return httpx.Response(400, json={"error": {"message": "transient stop"}})
        return completion(body, task["canonical_solution"])

    with monkeypatch.context() as m:
        with pytest.raises(SystemExit):
            _concurrency_run(m, tmp_path, {}, ["-x", "1"], handle)

    assert len(seen_prompts) == 2
    checkpoint = json.loads((tmp_path / "out" / "checkpoint_m.json").read_text())
    assert checkpoint["completed_tasks"] == 1

    seen_prompts.clear()
    fail_second = False
    with monkeypatch.context() as m:
        tasks = _concurrency_run(m, tmp_path, {}, ["-x", "1", "--resume"], handle)

    # Only the 2 remaining tasks should be requested on resume.
    assert len(seen_prompts) == 2
    result_file, = (tmp_path / "out").glob("m__t-0.0_r-none_i-none_????????_??????.json")
    result = json.loads(result_file.read_text())
    assert result["completed_tasks"] == 3
    assert result["passed_tasks"] == 3
    assert [r["task_id"] for r in result["results"]] == [t["task_id"] for t in tasks]


def test_resume_rejects_mismatched_checkpoint(monkeypatch, tmp_path, capsys):
    def handle(body, tasks):
        if body["max_tokens"] == 1:
            return completion(body, "OK")
        return httpx.Response(400, json={"error": {"message": "stop"}})

    with monkeypatch.context() as m:
        with pytest.raises(SystemExit):
            _concurrency_run(m, tmp_path, {}, ["-x", "1"], handle)

    with monkeypatch.context() as m:
        with pytest.raises(SystemExit):
            _concurrency_run(
                m, tmp_path, {}, ["-x", "1", "--max-tokens", "128", "--resume"], handle
            )

    assert "mismatch on 'max_tokens'" in capsys.readouterr().err
