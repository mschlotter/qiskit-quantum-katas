"""Checkpoint compatibility and cancellation regression tests."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from benchmark import runner
from benchmark.config import BenchmarkConfig, ModelConfig, PromptConfig, ProviderType, RunConfig
from benchmark.evaluator import EvaluationResult
from benchmark.models import GenerationResult, Provider


class StubProvider(Provider):
    def _generate_impl(self, prompt, system_prompt=None):
        return GenerationResult("code", 0, 0, 1, self.config.model_id)


def make_runner(tmp_path):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text("\n".join(json.dumps({
        "task_id": f"T/{i}", "prompt": "prompt", "canonical_solution": "pass",
        "test": "pass", "entry_point": "f",
    }) for i in range(3)))
    model = ModelConfig(ProviderType.LOCAL, "m")
    benchmark = runner.BenchmarkRunner(
        config=BenchmarkConfig(model=model, dataset_path=dataset, output_dir=tmp_path),
        provider=StubProvider(model),
    )
    benchmark._run_single_task = lambda task, idx: (
        GenerationResult("code", 0, 0, 1, "m"), EvaluationResult(True, True, True),
    )
    return benchmark


def test_final_checkpoint_resumes_without_requests(tmp_path):
    benchmark = make_runner(tmp_path)
    first = benchmark.run(model_name="m")
    checkpoint = json.loads((tmp_path / "checkpoint_m.json").read_text())
    assert checkpoint["completed_tasks"] == 3
    assert checkpoint["end_time"] == first.end_time

    def unexpected(*args):
        pytest.fail("Completed tasks must not be regenerated")

    benchmark._run_single_task = unexpected
    resumed = benchmark.run(model_name="m", resume=True)
    assert resumed.passed_tasks == 3
    assert resumed.start_time == first.start_time


@pytest.mark.parametrize("setting", [
    "aggregate", "vary_temperature", "temperatures", "temperature",
    "reasoning_effort", "max_tokens", "extra_body", "prompt", "evaluation_timeout", "dataset",
])
def test_resume_rejects_changed_actual_settings(tmp_path, setting):
    benchmark = make_runner(tmp_path)
    benchmark.config.runs = RunConfig(num_runs=3)
    benchmark.run(model_name="m")
    if setting == "aggregate":
        benchmark.config.runs.aggregate_method = "all"
    elif setting == "vary_temperature":
        benchmark.config.runs.vary_temperature = False
    elif setting == "temperatures":
        benchmark.config.runs.temperatures = [0.1, 0.2]
    elif setting == "prompt":
        benchmark.config.prompt = PromptConfig(instructions="Different instructions")
    elif setting == "evaluation_timeout":
        benchmark.config.evaluation.timeout_seconds = 60
    elif setting == "dataset":
        path = benchmark.config.dataset_path
        path.write_text(path.read_text().replace('"prompt": "prompt"', '"prompt": "changed"'))
        benchmark.dataset = runner.load_dataset(path)
    else:
        values = {
            "temperature": 0.8, "reasoning_effort": "high",
            "max_tokens": 128, "extra_body": {"top_p": 0.9},
        }
        benchmark.model_config = replace(benchmark.model_config, **{setting: values[setting]})
    with pytest.raises(ValueError, match="mismatch"):
        benchmark.run(model_name="m", resume=True)


def test_resume_rejects_missing_compatibility_fields_without_overwriting(tmp_path):
    benchmark = make_runner(tmp_path)
    benchmark.run(model_name="m")
    path = tmp_path / "checkpoint_m.json"
    data = json.loads(path.read_text())
    del data["run_settings"]["aggregate"]
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="lacks compatibility field 'aggregate'"):
        benchmark.run(model_name="m", resume=True)
    assert path.read_bytes() == original


def test_resume_allows_operational_changes_and_cannot_override_signature(tmp_path):
    benchmark = make_runner(tmp_path)
    benchmark.run(model_name="m", run_settings={"aggregate": "wrong", "temperature": 2})
    benchmark.model_config = replace(benchmark.model_config, timeout=120)
    result = benchmark.run(model_name="m", resume=True, concurrency=2)
    assert result.completed_tasks == 3
    assert result.run_settings["aggregate"] == "majority"
    assert result.run_settings["temperature"] == 0


def test_resume_retries_generation_errors_but_keeps_evaluation_failures(tmp_path):
    benchmark = make_runner(tmp_path)
    benchmark.run(model_name="m")
    path = tmp_path / "checkpoint_m.json"
    data = json.loads(path.read_text())
    data["results"][0]["generation"]["error"] = "429"
    data["results"][1]["evaluation"].update(passed=False, error_message="Assertion failed")
    path.write_text(json.dumps(data))
    requested = []
    generate = benchmark._run_single_task

    def track(task, idx):
        requested.append(task.task_id)
        return generate(task, idx)

    benchmark._run_single_task = track
    result = benchmark.run(model_name="m", resume=True)
    assert requested == ["T/0"]
    assert result.completed_tasks == 3
    assert result.passed_tasks == 2
    assert result.error_tasks == 1


@pytest.mark.parametrize("failure", ["generation", "exception", "interrupt"])
@pytest.mark.parametrize("num_runs", [1, 2])
def test_failure_drains_inflight_success_into_checkpoint(tmp_path, monkeypatch, failure, num_runs):
    benchmark = make_runner(tmp_path)
    benchmark.config.runs.num_runs = num_runs
    started = threading.Event()
    release = threading.Event()

    class DrainingExecutor(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            release.set()
            return super().shutdown(*args, **kwargs)

    monkeypatch.setattr(runner, "ThreadPoolExecutor", DrainingExecutor)

    def generate(task, idx):
        if task.task_id == "T/0":
            assert started.wait(5)
            if failure == "exception":
                raise ValueError("worker failed")
            if failure == "interrupt":
                raise KeyboardInterrupt()
            return GenerationResult("", 0, 0, 1, "m", error="429"), EvaluationResult(
                False, False, False,
            )
        started.set()
        assert release.wait(5)
        return GenerationResult("code", 0, 0, 1, "m"), EvaluationResult(True, True, True)

    benchmark._run_single_task = generate
    error = {"generation": RuntimeError, "exception": ValueError, "interrupt": KeyboardInterrupt}
    with pytest.raises(error[failure]):
        benchmark.run(model_name="m", concurrency=2, stop_on_generation_error=True)
    data = json.loads((tmp_path / "checkpoint_m.json").read_text())
    # Only fully evaluated tasks are reusable; interrupted multi-run tasks are rerun.
    completed = [item["task_id"] for item in data["results"]]
    if num_runs == 1:
        assert "T/1" in completed
        assert set(completed) <= {"T/1", "T/2"}
    else:
        assert completed == []
    assert data["completed_tasks"] == data["passed_tasks"] == len(completed)
    assert data["end_time"] is None


def test_atomic_checkpoint_write_preserves_previous_file_on_error(tmp_path, monkeypatch):
    benchmark = make_runner(tmp_path)
    result = benchmark.run(model_name="m")
    path = tmp_path / "checkpoint_m.json"
    original = path.read_bytes()

    def fail_dump(data, stream, **kwargs):
        stream.write("partial")
        raise OSError("disk write failed")

    monkeypatch.setattr(runner.json, "dump", fail_dump)
    with pytest.raises(OSError, match="disk write failed"):
        result.save(path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
