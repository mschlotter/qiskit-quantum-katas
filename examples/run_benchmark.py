#!/usr/bin/env python3
"""Run one task against a model defined in a models.*.json registry.

Usage (from the repository root):
    uv run python examples/run_benchmark.py

Needs a reachable endpoint for the model (see LOCAL_BASE_URL / LOCAL_API_KEY in .env).
Edit the model name and task_ids below; remove task_ids to run the whole dataset.
"""

from pathlib import Path

from benchmark import BenchmarkConfig, BenchmarkRunner, get_model_config


def main() -> None:
    config = BenchmarkConfig(
        model=get_model_config("qwen3.8-flash-next"),
        dataset_path=Path("dataset/qiskit_quantumkatas.jsonl"),
        task_ids=["BasicGates/1.1"],
    )
    results = BenchmarkRunner(config=config).run()
    results.save("results/example.json")
    print(f"{results.passed_tasks}/{results.completed_tasks} tasks passed")


if __name__ == "__main__":  # required: the evaluator uses spawn multiprocessing
    main()
