#!/usr/bin/env python3
"""Run one task against a model defined in a models.*.json registry."""

from pathlib import Path

from benchmark import BenchmarkConfig, BenchmarkRunner, get_model_config

config = BenchmarkConfig(
    model=get_model_config("qwen3.8-flash-next"),
    dataset_path=Path("dataset/qiskit_quantumkatas.jsonl"),
    task_ids=["BasicGates/1.1"],
)
results = BenchmarkRunner(config=config).run()
results.save("results/example.json")
print(f"{results.passed_tasks}/{results.completed_tasks} tasks passed")
