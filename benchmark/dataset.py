"""Dataset loading for the Katas and Qiskit HumanEval benchmarks."""

import ast
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Task:
    """A benchmark task from the dataset."""

    task_id: str
    prompt: str
    canonical_solution: str
    test: str
    entry_point: str
    test_style: str = "katas"
    test_imports: str = ""

    @property
    def category(self) -> str:
        return self.task_id.split("/")[0]


@dataclass
class Dataset:
    tasks: list[Task]
    name: str
    sha256: str
    skipped: tuple[str, ...] = ()


HUMAN_EVAL_ENV = "QISKIT_HUMAN_EVAL_DIR"
KATAS_DATASET = Path(__file__).resolve().parent.parent / "dataset" / "qiskit_quantumkatas.jsonl"
HUMAN_EVAL_DATASETS = {
    "hevl1": "dataset_qiskit_test_human_eval.json",
    "hevl2": "dataset_qiskit_test_human_eval_hard.json",
}
DATASET_CHOICES = ("katas", *HUMAN_EVAL_DATASETS)


def load_skip_ids(path: Path) -> frozenset[str]:
    """Read task IDs to skip: one per line, '#' starts a comment. Missing file means none."""
    if not path.is_file():
        return frozenset()
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))


def resolve_dataset(name: str) -> tuple[Path, frozenset[str]]:
    """Map a --dataset choice to its file path and the task IDs to skip."""
    if name == "katas":
        return KATAS_DATASET, frozenset()
    repo = os.environ.get(HUMAN_EVAL_ENV)
    if not repo:
        raise ValueError(f"Set {HUMAN_EVAL_ENV} to your qiskit-human-eval checkout to use {name}")
    root = Path(repo).expanduser()
    path = root / "dataset" / HUMAN_EVAL_DATASETS[name]
    if not path.is_file():
        raise ValueError(f"{path} not found; check {HUMAN_EVAL_ENV}")
    return path, load_skip_ids(root / "scripts" / "skip_benchmark.txt")


def load_dataset(path: Path, skip_ids: frozenset[str] = frozenset()) -> Dataset:
    """Load Katas JSONL or a Qiskit HumanEval JSON array, omitting tasks in skip_ids."""
    data = path.read_bytes()
    text = data.decode("utf-8")
    human_eval = text.lstrip().startswith("[")
    rows = json.loads(text) if human_eval else [json.loads(line) for line in text.splitlines()]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset must contain at least one task")
    skipped = sorted(
        row["task_id"] for row in rows if isinstance(row, dict) and row.get("task_id") in skip_ids
    )
    rows = [row for row in rows if not (isinstance(row, dict) and row.get("task_id") in skip_ids)]
    if not rows:
        raise ValueError("Dataset must contain at least one task")
    tasks = []
    editions = set()
    ids = set()
    for row in rows:
        fields = ("task_id", "prompt", "canonical_solution", "test", "entry_point")
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip() for field in fields
        ):
            raise ValueError(f"Every task must have nonempty string fields: {', '.join(fields)}")
        if row["task_id"] in ids:
            raise ValueError(f"Duplicate task ID: {row['task_id']}")
        ids.add(row["task_id"])
        imports = ""
        if human_eval:
            if not row["task_id"].startswith("qiskitHumanEval/"):
                raise ValueError("JSON arrays must contain Qiskit HumanEval tasks")
            try:
                test = ast.parse(row["test"])
            except SyntaxError as error:
                raise ValueError(f"{row['task_id']}: invalid test: {error}") from error
            if not any(isinstance(n, ast.FunctionDef) and n.name == "check" for n in test.body):
                raise ValueError(f"{row['task_id']}: missing check(candidate)")
            try:
                prompt = ast.parse(row["prompt"])
            except SyntaxError:
                prompt = None
            standard = prompt is not None and any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == row["entry_point"] for n in prompt.body
            )
            editions.add("standard" if standard else "hard")
            if standard:
                imports = "\n".join(
                    ast.get_source_segment(row["prompt"], node)
                    for node in prompt.body if isinstance(node, (ast.Import, ast.ImportFrom))
                )
        tasks.append(Task(
            *(row[field] for field in fields),
            test_style="human_eval" if human_eval else "katas",
            test_imports=imports,
        ))
    if len(editions) > 1:
        raise ValueError("HumanEval dataset mixes standard and hard prompts")
    name = f"qiskit-humaneval-{editions.pop()}" if human_eval else path.stem
    digest = hashlib.sha256(data)
    if skipped:
        digest.update(("\nskipped:" + ",".join(skipped)).encode())
    return Dataset(tasks, name, digest.hexdigest(), tuple(skipped))
