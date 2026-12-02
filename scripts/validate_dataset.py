#!/usr/bin/env python3
"""Check that every canonical solution passes its own test.

Usage: uv run python scripts/validate_dataset.py [CATEGORY]
"""

import sys
from pathlib import Path

from benchmark.dataset import load_dataset
from benchmark.evaluator import evaluate_solution

DATASET = Path("dataset/qiskit_quantumkatas.jsonl")


def main() -> None:
    category = sys.argv[1] if len(sys.argv) > 1 else None
    tasks = [t for t in load_dataset(DATASET).tasks if category in (None, t.category)]
    failures = []
    for task in tasks:
        result = evaluate_solution(
            task.canonical_solution, task.test, task.entry_point, timeout=30.0,
        )
        if not result.passed:
            failures.append((task.task_id, result.error_message))
    print(f"{len(tasks) - len(failures)}/{len(tasks)} canonical solutions pass")
    for task_id, error in failures:
        print(f"  FAIL {task_id}: {(error or '')[:120]}")
    sys.exit(bool(failures))


if __name__ == "__main__":  # required: the evaluator uses spawn multiprocessing
    main()
