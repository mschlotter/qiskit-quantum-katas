"""Benchmark runner for quantum katas dataset."""

import hashlib
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .config import (
    BenchmarkConfig,
    ModelConfig,
)
from .dataset import (
    Task,
    load_dataset,
)
from .evaluator import EvaluationResult, evaluate_solution
from .models import GenerationResult, Provider, create_provider
from .variants import (
    Instructions,
)

load_dotenv()


@dataclass
class TaskResult:
    """Result for a single benchmark task."""

    task_id: str
    category: str
    entry_point: str
    generation: GenerationResult
    evaluation: EvaluationResult
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "entry_point": self.entry_point,
            "generation": asdict(self.generation),
            "evaluation": asdict(self.evaluation),
            "timestamp": self.timestamp,
        }


@dataclass
class BenchmarkResults:
    """Collection of benchmark results."""

    model_id: str
    provider: str
    total_tasks: int
    completed_tasks: int
    passed_tasks: int
    failed_tasks: int
    error_tasks: int
    results: list[TaskResult]
    start_time: str
    end_time: Optional[str] = None
    run_settings: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "passed_tasks": self.passed_tasks,
            "failed_tasks": self.failed_tasks,
            "error_tasks": self.error_tasks,
            "pass_rate": self.pass_rate,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "run_settings": self.run_settings,
            "results": [r.to_dict() for r in self.results],
        }

    def save(self, path: Path, *, exclusive: bool = False):
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if exclusive:
            with open(path, "x", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
            return

        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @property
    def pass_rate(self) -> float:
        if self.completed_tasks == 0:
            return 0.0
        return self.passed_tasks / self.completed_tasks


class BenchmarkRunner:
    """Runs benchmarks against LLM providers."""

    def __init__(
        self,
        config: Optional[BenchmarkConfig] = None,
        provider: Optional[Provider] = None,
        model_config: Optional[ModelConfig] = None,
        dataset_path: Optional[Path] = None,
    ):
        if provider:
            self.provider = provider
            self.model_config = provider.config
        elif model_config:
            self.model_config = model_config
            self.provider = create_provider(model_config)
        elif config:
            self.model_config = config.model
            self.provider = create_provider(config.model)
        else:
            raise ValueError("Must provide config, provider, or model_config")

        self.config = config or BenchmarkConfig(model=self.model_config)
        if dataset_path:
            self.config.dataset_path = Path(dataset_path)

        self.dataset = load_dataset(self.config.dataset_path, self.config.skip_task_ids)
        self.tasks = [
            task for task in self.dataset.tasks
            if (not self.config.task_ids or task.task_id in self.config.task_ids)
            and (not self.config.categories or task.category in self.config.categories)
        ]

    def _run_single_task(self, task: Task) -> tuple[GenerationResult, EvaluationResult]:
        """Generate and grade one task."""
        system_prompt = self.config.prompt.get_system_prompt()
        generation = self.provider.generate(task.prompt, system_prompt)

        if generation.error:
            evaluation = EvaluationResult(
                passed=False,
                syntax_valid=False,
                test_passed=False,
                error_message=f"Generation error: {generation.error}",
            )
        else:
            evaluation = evaluate_solution(
                code=generation.content,
                test_code=task.test,
                entry_point=task.entry_point,
                timeout=self.config.evaluation.timeout_seconds,
                test_style=task.test_style,
                test_imports=task.test_imports,
            )

        return generation, evaluation

    def _load_checkpoint(
        self,
        checkpoint_path: Path,
        results: BenchmarkResults,
        valid_task_ids: set[str],
    ) -> set[str]:
        """Load compatible completed tasks from an existing checkpoint file."""
        with open(checkpoint_path, encoding="utf-8") as f:
            data = json.load(f)

        if data.get("model_id") != results.model_id:
            raise ValueError(
                f"Checkpoint {checkpoint_path} is for model '{data.get('model_id')}', "
                f"not '{results.model_id}'"
            )
        if data.get("provider") != results.provider:
            raise ValueError(f"Checkpoint {checkpoint_path} provider mismatch")

        saved_settings = data.get("run_settings") or {}
        current_settings = results.run_settings or {}
        for key in (
            "dataset_sha256",
            "temperature",
            "reasoning_effort",
            "system_prompt_sha256",
            "max_tokens",
            "extra_body",
            "evaluation_timeout",
        ):
            if key not in saved_settings:
                raise ValueError(
                    f"Checkpoint {checkpoint_path} lacks compatibility field '{key}'. "
                    "Restart without --resume in a new output directory."
                )
            if saved_settings[key] != current_settings[key]:
                raise ValueError(
                    f"Checkpoint {checkpoint_path} mismatch on '{key}': "
                    f"{saved_settings[key]!r} != {current_settings[key]!r}"
                )

        if isinstance(data.get("start_time"), str):
            results.start_time = data["start_time"]

        completed_ids: set[str] = set()
        for entry in data.get("results", []):
            task_id = entry.get("task_id")
            if task_id not in valid_task_ids or task_id in completed_ids:
                continue
            generation = GenerationResult(**entry["generation"])
            if generation.error:
                continue
            evaluation = EvaluationResult(**entry["evaluation"])
            task_result = TaskResult(
                task_id=task_id,
                category=entry["category"],
                entry_point=entry["entry_point"],
                generation=generation,
                evaluation=evaluation,
                timestamp=entry.get("timestamp", results.start_time),
            )
            results.results.append(task_result)
            results.completed_tasks += 1
            if evaluation.passed:
                results.passed_tasks += 1
            elif evaluation.error_message:
                results.error_tasks += 1
            else:
                results.failed_tasks += 1
            completed_ids.add(task_id)

        return completed_ids

    def run(
        self,
        verbose: Optional[bool] = None,
        progress_callback: Optional[callable] = None,
        model_name: Optional[str] = None,
        debug: bool = False,
        run_settings: Optional[dict] = None,
        stop_on_generation_error: bool = False,
        concurrency: int = 1,
        limiter: Optional[threading.Semaphore] = None,
        resume: bool = False,
        instructions: Optional[Instructions] = None,
    ) -> BenchmarkResults:
        """Run the benchmark on all tasks.

        Args:
            verbose: Print progress to stdout
            progress_callback: Called after each finished task with
                (model_name, completed, total, passed, status, task_id)
            model_name: Model name for progress reporting (defaults to model_id)
            debug: Print raw model responses for failed tasks
            concurrency: Maximum tasks of this run in flight at once
            limiter: Optional semaphore shared with other runs of the same model
            resume: Resume from an existing checkpoint file if present
            instructions: Optional injected instructions used to name the checkpoint file
        """
        verbose = verbose if verbose is not None else self.config.verbose
        model_name = model_name or self.model_config.model_id

        results = BenchmarkResults(
            model_id=self.model_config.model_id,
            provider=self.model_config.provider.value,
            total_tasks=len(self.tasks),
            completed_tasks=0,
            passed_tasks=0,
            failed_tasks=0,
            error_tasks=0,
            results=[],
            start_time=datetime.now().isoformat(),
            run_settings={
                **(run_settings or {}),
                "dataset": self.dataset.name,
                "dataset_sha256": self.dataset.sha256,
                "temperature": self.model_config.temperature,
                "reasoning_effort": self.model_config.reasoning_effort,
                "system_prompt_sha256": hashlib.sha256(
                    self.config.prompt.get_system_prompt().encode()
                ).hexdigest(),
                "max_tokens": self.model_config.max_tokens,
                "extra_body": self.model_config.extra_body,
                "evaluation_timeout": self.config.evaluation.timeout_seconds,
            },
        )

        checkpoint_stem = _result_stem(model_name, self.model_config, instructions)
        checkpoint_path = self.config.output_dir / f"checkpoint_{checkpoint_stem}.json"

        order = {task.task_id: index for index, task in enumerate(self.tasks)}
        pending_tasks = list(self.tasks)
        if resume and checkpoint_path.exists():
            completed_ids = self._load_checkpoint(checkpoint_path, results, set(order))
            pending_tasks = [task for task in self.tasks if task.task_id not in completed_ids]
            print(
                f"Resuming {model_name} from {checkpoint_path}: "
                f"{len(completed_ids)}/{len(self.tasks)} completed, "
                f"{len(pending_tasks)} remaining",
                flush=True,
            )

        cancelled = threading.Event()

        def run_task(task: Task) -> Optional[tuple[GenerationResult, EvaluationResult]]:
            if limiter:
                with limiter:
                    if cancelled.is_set():
                        return None
                    outcome = self._run_single_task(task)
            elif cancelled.is_set():
                return None
            else:
                outcome = self._run_single_task(task)
            if outcome[0].error and stop_on_generation_error:
                cancelled.set()
            return outcome

        if pending_tasks:
            executor = ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending_tasks))))
            futures = {}
            recorded = set()

            def record_future(future):
                if future.cancelled() or future in recorded:
                    return
                outcome = future.result()
                if outcome is None or (stop_on_generation_error and outcome[0].error):
                    return
                recorded.add(future)
                self._record(
                    results, futures[future], *outcome, verbose, debug,
                    progress_callback, model_name,
                )

            try:
                futures = {executor.submit(run_task, task): task for task in pending_tasks}
                for future in as_completed(futures):
                    if future.cancelled():
                        continue
                    task = futures[future]
                    outcome = future.result()
                    if stop_on_generation_error and outcome and outcome[0].error:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            f"{task.task_id}: generation failed: {outcome[0].error}"
                        )
                    record_future(future)
                    if results.completed_tasks % self.config.checkpoint_interval == 0:
                        results.results.sort(key=lambda r: order[r.task_id])
                        results.save(checkpoint_path)
                results.end_time = datetime.now().isoformat()
            finally:
                cancelled.set()
                executor.shutdown(wait=True, cancel_futures=True)
                for future in futures:
                    if not future.cancelled() and future.exception() is None:
                        record_future(future)
                results.results.sort(key=lambda r: order[r.task_id])
                results.save(checkpoint_path)

        results.results.sort(key=lambda r: order[r.task_id])
        if not pending_tasks:
            results.end_time = datetime.now().isoformat()
            results.save(checkpoint_path)
        return results

    def _record(
        self, results, task, generation, evaluation, verbose, debug, progress_callback, model_name,
    ) -> None:
        """Add one finished task to the results (called from a single thread)."""
        if verbose:
            print(f"[{results.completed_tasks + 1}/{len(self.tasks)}] {task.task_id}...",
                  end=" ", flush=True)

        task_result = TaskResult(
            task_id=task.task_id,
            category=task.category,
            entry_point=task.entry_point,
            generation=generation,
            evaluation=evaluation,
        )
        results.results.append(task_result)
        results.completed_tasks += 1

        if evaluation.passed:
            results.passed_tasks += 1
            status = "PASS"
            if verbose:
                print("PASS")
        elif generation.error or evaluation.error_message:
            results.error_tasks += 1
            status = "ERROR"
            error_msg = generation.error or evaluation.error_message or "Unknown error"
            if verbose:
                print(f"ERROR: {error_msg[:50]}...")
        else:
            results.failed_tasks += 1
            status = "FAIL"
            if verbose:
                print("FAIL")

        if debug and not evaluation.passed:
            print(f"\n--- DEBUG: {task.task_id} ---")
            if generation.error or evaluation.error_message:
                print(f"Error: {generation.error or evaluation.error_message}")
            print(f"Response ({len(generation.content)} chars):")
            print(generation.content[:1000] if generation.content else "(empty)")
            if len(generation.content) > 1000:
                print(f"... ({len(generation.content) - 1000} more chars)")
            print("--- END DEBUG ---\n")

        # Progress callback for parallel monitoring
        if progress_callback:
            progress_callback(
                model_name,
                results.completed_tasks,
                len(self.tasks),
                results.passed_tasks,
                status,
                task.task_id,
            )

def _safe_filename(value: str) -> str:
    """Make a model or variant name safe for an output filename."""
    import re

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")[:96]
    if safe == value and safe:
        return safe
    return f"{safe or 'model'}-{hashlib.sha256(value.encode()).hexdigest()[:10]}"


def _result_stem(
    name: str, model: ModelConfig, instructions: Optional[Instructions] = None,
) -> str:
    """Build the filename stem shared by result and checkpoint files."""
    instruction_id = (
        f"{_safe_filename(instructions.name[:48])}-{instructions.sha256[:4]}"
        if instructions and instructions.sha256 else "none"
    )
    return (
        f"{_safe_filename(name)}__t-{model.temperature}_"
        f"r-{model.reasoning_effort or 'none'}_i-{instruction_id}"
    )


def save_result(
    results: BenchmarkResults, output_dir: Path, name: str, model: ModelConfig,
    instructions: Optional[Instructions] = None,
) -> Path:
    stem = _result_stem(name, model, instructions)
    while True:
        now = datetime.now()
        output = output_dir / f"{stem}_{now:%Y%m%d_%H%M%S}.json"
        try:
            results.save(output, exclusive=True)
            return output
        except FileExistsError:
            time.sleep(1 - now.microsecond / 1_000_000)
