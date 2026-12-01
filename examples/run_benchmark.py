#!/usr/bin/env python3
"""Run one task against a model defined in a models.*.json registry."""

from pathlib import Path

from benchmark import BenchmarkRunner, get_model_config

model = get_model_config("qwen3.8-flash-next")
runner = BenchmarkRunner(
    model_config=model,
    dataset_path=Path("dataset/qiskit_quantumkatas.jsonl"),
)
runner.config.task_ids = ["BasicGates/1.1"]
results = runner.run()
results.save("results/example.json")
print(f"{results.passed_tasks}/{results.completed_tasks} tasks passed")
