"""Benchmark runner for quantum katas dataset."""

import ast
import hashlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .config import (
    REASONING_EFFORTS,
    BenchmarkConfig,
    ModelConfig,
    PromptConfig,
    PromptStrategy,
    ProviderType,
    RunConfig,
    find_models,
    load_models_from_json,
    resolve_models,
)
from .endpoints import (
    discover_models,
    local_base_url,
    normalize_base_url,
)
from .evaluator import EvaluationResult, evaluate_solution
from .models import GenerationResult, Provider, create_provider
from .variants import (
    Instructions,
    Variant,
    apply_variant,
    build_variants,
    load_instructions,
)

load_dotenv()


def load_few_shot_examples(dataset_path: Path, n: int, exclude_ids: list[str] = None) -> list[dict]:
    """Load n few-shot examples from the dataset.

    Args:
        dataset_path: Path to the JSONL dataset
        n: Number of examples to load
        exclude_ids: Task IDs to exclude (e.g., the current task being evaluated)

    Returns:
        List of {prompt, solution} dicts
    """
    exclude_ids = exclude_ids or []
    examples = []

    with open(dataset_path) as f:
        for line in f:
            data = json.loads(line)
            if data["task_id"] in exclude_ids:
                continue
            # Prefer simpler tasks for examples
            if data["task_id"].startswith(("BasicGates/", "Superposition/")):
                examples.append({
                    "prompt": data["prompt"],
                    "solution": data["canonical_solution"],
                })
            if len(examples) >= n:
                break

    return examples


def format_few_shot_prompt(task_prompt: str, examples: list[dict]) -> str:
    """Format a prompt with few-shot examples."""
    parts = ["Here are some examples of quantum computing implementations:\n"]

    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}:")
        parts.append(f"Task: {ex['prompt'][:200]}...")
        parts.append(f"Solution:\n```python\n{ex['solution']}\n```\n")

    parts.append("Now implement the following:\n")
    parts.append(task_prompt)

    return "\n".join(parts)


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
            "pass_rate": self.passed_tasks / self.completed_tasks if self.completed_tasks > 0 else 0,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "run_settings": self.run_settings,
            "results": [r.to_dict() for r in self.results],
        }

    def save(self, path: Path, *, exclusive: bool = False):
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x" if exclusive else "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @property
    def pass_rate(self) -> float:
        if self.completed_tasks == 0:
            return 0.0
        return self.passed_tasks / self.completed_tasks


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


def load_dataset(path: Path) -> Dataset:
    """Load Katas JSONL or a Qiskit HumanEval JSON array."""
    data = path.read_bytes()
    text = data.decode("utf-8")
    human_eval = text.lstrip().startswith("[")
    rows = json.loads(text) if human_eval else [json.loads(line) for line in text.splitlines()]
    if not isinstance(rows, list) or not rows:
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
    return Dataset(tasks, name, hashlib.sha256(data).hexdigest())


def load_tasks(
    path: Path, task_ids: Optional[list[str]] = None, categories: Optional[list[str]] = None,
) -> list[Task]:
    return [
        task for task in load_dataset(path).tasks
        if (not task_ids or task.task_id in task_ids)
        and (not categories or task.category in categories)
    ]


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

        self.dataset = load_dataset(self.config.dataset_path)
        if self.dataset.name.startswith("qiskit-humaneval-") and (
            self.config.prompt.strategy.value.startswith("few_shot_")
        ):
            raise ValueError("Few-shot prompting is not supported for Qiskit HumanEval")
        self.tasks = [
            task for task in self.dataset.tasks
            if (not self.config.task_ids or task.task_id in self.config.task_ids)
            and (not self.config.categories or task.category in self.config.categories)
        ]
        self._providers = {self.model_config.temperature: self.provider}
        self._providers_lock = threading.Lock()

    def _provider_for(self, temperature: float) -> Provider:
        """Return a provider for one temperature without mutating shared configuration."""
        with self._providers_lock:
            if temperature not in self._providers:
                self._providers[temperature] = create_provider(
                    replace(self.model_config, temperature=temperature)
                )
            return self._providers[temperature]

    def _prepare_prompt(self, task: Task) -> tuple[str, str]:
        """Prepare the prompt and system prompt for a task.

        Returns:
            (task_prompt, system_prompt)
        """
        system_prompt = self.config.prompt.get_system_prompt()
        task_prompt = task.prompt

        # Handle few-shot prompting
        strategy = self.config.prompt.strategy
        if strategy in (PromptStrategy.FEW_SHOT_1, PromptStrategy.FEW_SHOT_3, PromptStrategy.FEW_SHOT_5):
            n_examples = int(strategy.value.split("_")[-1])
            examples = self.config.prompt.few_shot_examples
            if not examples:
                # Load examples from dataset
                examples = load_few_shot_examples(
                    self.config.dataset_path,
                    n=n_examples,
                    exclude_ids=[task.task_id],
                )
            task_prompt = format_few_shot_prompt(task.prompt, examples[:n_examples])

        return task_prompt, system_prompt

    def _run_single_task(self, task: Task, run_idx: int = 0) -> tuple[GenerationResult, EvaluationResult]:
        """Run a single task and return generation and evaluation results."""
        task_prompt, system_prompt = self._prepare_prompt(task)

        temperature = self.model_config.temperature
        if self.config.runs.num_runs > 1 and run_idx > 0 and self.config.runs.vary_temperature:
            # Use slightly different temperatures for variance
            temps = self.config.runs.temperatures
            if len(temps) > 1:
                temperature = temps[run_idx % len(temps)]
            else:
                temperature = min(0.3, 0.1 * run_idx)

        generation = self._provider_for(temperature).generate(task_prompt, system_prompt)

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
        """
        verbose = verbose if verbose is not None else self.config.verbose
        model_name = model_name or self.model_config.model_id
        num_runs = self.config.runs.num_runs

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
                "num_runs": num_runs,
                "aggregate": self.config.runs.aggregate_method,
                "vary_temperature": self.config.runs.vary_temperature and num_runs > 1,
                "prompt_strategy": self.config.prompt.strategy.value,
                "system_prompt": self.config.prompt.system_prompt,
                "dataset": self.dataset.name,
                "dataset_sha256": self.dataset.sha256,
                **(run_settings or {}),
            },
        )

        checkpoint_id = _safe_filename(model_name)
        if self.config.variant_label:
            checkpoint_id += "__" + _safe_filename(self.config.variant_label)
        checkpoint_path = self.config.output_dir / f"checkpoint_{checkpoint_id}.json"

        cancelled = threading.Event()

        def run_task(task: Task) -> list[tuple[GenerationResult, EvaluationResult]]:
            all_runs = []
            for run_idx in range(num_runs):
                if cancelled.is_set():
                    break
                if limiter:
                    with limiter:
                        all_runs.append(self._run_single_task(task, run_idx))
                else:
                    all_runs.append(self._run_single_task(task, run_idx))
                if all_runs[-1][0].error and stop_on_generation_error:
                    cancelled.set()
                    break
            return all_runs

        order = {task.task_id: index for index, task in enumerate(self.tasks)}
        executor = ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(self.tasks))))
        try:
            futures = {executor.submit(run_task, task): task for task in self.tasks}
            for future in as_completed(futures):
                task = futures[future]
                all_runs = future.result()
                failure = next((g.error for g, _ in all_runs if g.error), None)
                if stop_on_generation_error and failure:
                    for pending in futures:
                        pending.cancel()
                    executor.shutdown(wait=True)
                    results.results.sort(key=lambda r: order[r.task_id])
                    results.save(checkpoint_path)
                    raise RuntimeError(f"{task.task_id}: generation failed: {failure}")
                if len(all_runs) < num_runs:
                    continue  # interrupted by another task's generation error
                self._record(results, task, all_runs, verbose, debug, progress_callback, model_name)
                if results.completed_tasks % self.config.checkpoint_interval == 0:
                    results.results.sort(key=lambda r: order[r.task_id])
                    results.save(checkpoint_path)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        results.results.sort(key=lambda r: order[r.task_id])
        results.end_time = datetime.now().isoformat()
        return results

    def _record(
        self, results, task, all_runs, verbose, debug, progress_callback, model_name,
    ) -> None:
        """Aggregate one finished task into the results (called from a single thread)."""
        num_runs = self.config.runs.num_runs
        if verbose:
            print(f"[{results.completed_tasks + 1}/{len(self.tasks)}] {task.task_id}...",
                  end=" ", flush=True)

        # Aggregate results from multiple runs
        if num_runs > 1:
            passed_runs = sum(1 for _, ev in all_runs if ev.passed)
            aggregate = self.config.runs.aggregate_method

            if aggregate == "majority":
                final_passed = passed_runs > num_runs // 2
            elif aggregate == "any":
                final_passed = passed_runs > 0
            elif aggregate == "all":
                final_passed = passed_runs == num_runs
            else:
                final_passed = all_runs[0][1].passed

            # Use the first passing run, or the first run if none passed
            best_idx = next((i for i, (_, ev) in enumerate(all_runs) if ev.passed), 0)
            generation, evaluation = all_runs[best_idx]

            # Override passed status based on aggregation
            if final_passed != evaluation.passed:
                evaluation = EvaluationResult(
                    passed=final_passed,
                    syntax_valid=evaluation.syntax_valid,
                    test_passed=final_passed,
                    error_message=evaluation.error_message,
                    error_type=evaluation.error_type,
                    stdout=evaluation.stdout,
                )
        else:
            generation, evaluation = all_runs[0]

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
            if verbose:
                error_msg = generation.error or evaluation.error_message or "Unknown error"
                print(f"ERROR: {error_msg[:50]}...")
            if debug:
                print(f"\n--- DEBUG: {task.task_id} ---")
                print(f"Error: {generation.error or evaluation.error_message}")
                print(f"Response ({len(generation.content)} chars):")
                print(generation.content[:1000] if generation.content else "(empty)")
                if len(generation.content) > 1000:
                    print(f"... ({len(generation.content) - 1000} more chars)")
                print("--- END DEBUG ---\n")
        else:
            results.failed_tasks += 1
            status = "FAIL"
            if verbose:
                print("FAIL")
            if debug:
                print(f"\n--- DEBUG: {task.task_id} ---")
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

    def run_single(self, task_id: str, verbose: bool = True) -> TaskResult:
        """Run benchmark on a single task."""
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if not task:
            raise ValueError(f"Task not found: {task_id}")

        if verbose:
            print(f"Running {task_id}...")

        generation, evaluation = self._run_single_task(task)

        return TaskResult(
            task_id=task.task_id,
            category=task.category,
            entry_point=task.entry_point,
            generation=generation,
            evaluation=evaluation,
        )


def run_single_model_benchmark(
    model_name: str,
    model_config: ModelConfig,
    dataset_path: Path,
    output_dir: Path,
    categories: Optional[list[str]],
    task_ids: Optional[list[str]],
    verbose: bool,
    progress_queue=None,
    prompt_config: Optional[PromptConfig] = None,
    run_config: Optional[RunConfig] = None,
) -> tuple[str, Path, float]:
    """Run benchmark for a single model. Used for parallel execution."""
    from .config import PromptConfig, RunConfig

    # When using progress queue, don't print verbose output (use queue instead)
    use_verbose = verbose and not progress_queue

    config = BenchmarkConfig(
        model=model_config,
        dataset_path=dataset_path,
        output_dir=output_dir,
        categories=categories,
        task_ids=task_ids,
        verbose=use_verbose,
        prompt=prompt_config or PromptConfig(),
        runs=run_config or RunConfig(),
    )

    runner = BenchmarkRunner(config=config)

    # Send initial progress
    if progress_queue:
        progress_queue.put((model_name, 0, len(runner.tasks), 0, "STARTED"))

    # Create progress callback that sends to queue
    def progress_callback(name, completed, total, passed, status, _task_id=None):
        if progress_queue:
            progress_queue.put((name, completed, total, passed, status))

    results = runner.run(
        verbose=use_verbose,
        progress_callback=progress_callback if progress_queue else None,
        model_name=model_name,
    )

    output_file = _save_result(results, output_dir, model_name, model_config)

    # Send completion
    if progress_queue:
        progress_queue.put((model_name, results.completed_tasks, len(runner.tasks), results.passed_tasks, "DONE"))

    return model_name, output_file, results.pass_rate


# Ablation study configurations
ABLATION_CONFIGS = [
    # (strategy, system_prompt, description)
    ("zero_shot", "default", "Zero-shot with default prompt"),
    ("zero_shot", "minimal", "Zero-shot with minimal prompt"),
    ("zero_shot", "detailed", "Zero-shot with detailed prompt"),
    ("few_shot_1", "default", "1-shot with default prompt"),
    ("few_shot_3", "default", "3-shot with default prompt"),
    ("few_shot_5", "default", "5-shot with default prompt"),
    ("chain_of_thought", "chain_of_thought", "Chain-of-thought prompting"),
]


def run_single_model_ablation(
    model_name: str,
    model_config: ModelConfig,
    configs: list[tuple[str, str, str]],
    dataset_path: Path,
    output_dir: Path,
    categories: Optional[list[str]],
    task_ids: Optional[list[str]],
    verbose: bool,
    num_runs: int,
    aggregate_method: str,
    progress_queue=None,
) -> dict:
    """Run ablation study for a single model. Used for parallel execution.

    Args:
        model_name: Name of the model
        model_config: Model configuration
        configs: List of (strategy, system_prompt, description) tuples
        dataset_path: Path to dataset
        output_dir: Output directory for results
        categories: Optional category filter
        task_ids: Optional task ID filter
        verbose: Whether to print progress
        num_runs: Number of runs per task
        aggregate_method: How to aggregate multiple runs
        progress_queue: Optional queue for progress updates

    Returns:
        Dictionary with model results for all configurations
    """
    run_config = RunConfig(
        num_runs=num_runs,
        aggregate_method=aggregate_method,
    )

    model_results = []

    if progress_queue:
        progress_queue.put((model_name, "STARTED", 0, len(configs), None))

    for config_idx, (strategy, system_prompt, desc) in enumerate(configs):
        if progress_queue:
            progress_queue.put((model_name, "CONFIG", config_idx, len(configs), desc))

        prompt_config = PromptConfig(
            strategy=PromptStrategy(strategy),
            system_prompt=system_prompt,
        )

        config = BenchmarkConfig(
            model=model_config,
            dataset_path=dataset_path,
            output_dir=output_dir,
            categories=categories,
            task_ids=task_ids,
            verbose=verbose and not progress_queue,
            prompt=prompt_config,
            runs=run_config,
        )

        runner = BenchmarkRunner(config=config)
        results = runner.run()

        output_file = _save_result(results, output_dir, model_name, model_config)

        model_results.append({
            "strategy": strategy,
            "system_prompt": system_prompt,
            "description": desc,
            "pass_rate": results.pass_rate,
            "passed": results.passed_tasks,
            "total": results.completed_tasks,
            "output_file": str(output_file),
        })

        if progress_queue:
            progress_queue.put((
                model_name, "RESULT", config_idx + 1, len(configs),
                f"{desc}: {results.pass_rate:.1%}"
            ))

    if progress_queue:
        progress_queue.put((model_name, "DONE", len(configs), len(configs), None))

    return {
        "model": model_name,
        "model_id": model_config.model_id,
        "results": model_results,
    }


def run_ablation_study(
    models_to_run: list[str],
    models: dict[str, ModelConfig],
    args,
    output_dir: Path,
):
    """Run ablation study across all prompting configurations.

    Runs each model with each prompting strategy combination and produces
    a summary comparison at the end. Supports parallel execution with --parallel.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Filter configs if specific strategies requested
    if args.ablation_strategies:
        configs = [
            (s, p, d) for s, p, d in ABLATION_CONFIGS
            if s in args.ablation_strategies
        ]
    else:
        configs = ABLATION_CONFIGS

    total_runs = len(models_to_run) * len(configs)
    parallel = args.parallel is not None and len(models_to_run) > 1

    print(f"\n{'='*70}")
    print("ABLATION STUDY" + (" (PARALLEL)" if parallel else ""))
    print(f"{'='*70}")
    print(f"Models: {', '.join(models_to_run)}")
    print(f"Configurations: {len(configs)}")
    print(f"Total benchmark runs: {total_runs}")
    if parallel:
        max_workers = args.parallel if args.parallel > 0 else len(models_to_run)
        print(f"Parallel workers: {max_workers}")
    print(f"{'='*70}\n")

    # Print configurations to run
    print("Configurations:")
    for i, (strategy, system_prompt, desc) in enumerate(configs, 1):
        print(f"  {i}. {desc} ({strategy} + {system_prompt})")
    print()

    all_results = []

    if parallel:
        # Parallel execution across models
        import threading
        from multiprocessing import Manager

        max_workers = args.parallel if args.parallel > 0 else len(models_to_run)

        manager = Manager()
        progress_queue = manager.Queue()
        stop_progress = threading.Event()

        def progress_monitor(queue):
            """Monitor progress queue and update display."""
            while not stop_progress.is_set():
                try:
                    msg = queue.get(timeout=0.5)
                    if msg is None:
                        break
                    model_name, status, current, total, info = msg

                    if status == "STARTED":
                        print(f"  [{model_name}] Started ablation study ({total} configs)", flush=True)
                    elif status == "CONFIG":
                        print(f"  [{model_name}] Running config {current + 1}/{total}: {info}", flush=True)
                    elif status == "RESULT":
                        print(f"  [{model_name}] Completed {current}/{total} - {info}", flush=True)
                    elif status == "DONE":
                        print(f"  [{model_name}] Completed all configurations", flush=True)
                except Exception:
                    pass

        # Start progress monitor thread
        monitor_thread = threading.Thread(target=progress_monitor, args=(progress_queue,), daemon=True)
        monitor_thread.start()

        print(f"Starting parallel ablation with {max_workers} workers...\n")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_single_model_ablation,
                    model_name,
                    models[model_name],
                    configs,
                    Path(args.dataset),
                    output_dir,
                    args.categories,
                    args.task_ids,
                    not args.quiet,
                    args.num_runs,
                    args.aggregate,
                    progress_queue,
                ): model_name
                for model_name in models_to_run
            }

            for future in as_completed(futures):
                model_name = futures[future]
                try:
                    result = future.result()
                    all_results.append(result)
                    best_rate = max(r["pass_rate"] for r in result["results"])
                    print(f"\n[{model_name}] COMPLETED - Best: {best_rate:.1%}")
                except Exception as e:
                    print(f"\n[{model_name}] FAILED: {e}")

        # Stop progress monitor
        stop_progress.set()
        progress_queue.put(None)
        monitor_thread.join(timeout=1.0)

    else:
        # Sequential execution
        run_count = 0
        for model_name in models_to_run:
            model_config = models[model_name]
            model_results = []

            print(f"\n{'='*60}")
            print(f"Model: {model_name} ({model_config.model_id})")
            print(f"{'='*60}")

            for strategy, system_prompt, desc in configs:
                run_count += 1
                print(f"\n[{run_count}/{total_runs}] {desc}...")

                prompt_config = PromptConfig(
                    strategy=PromptStrategy(strategy),
                    system_prompt=system_prompt,
                )

                run_config = RunConfig(
                    num_runs=args.num_runs,
                    aggregate_method=args.aggregate,
                )

                config = BenchmarkConfig(
                    model=model_config,
                    dataset_path=Path(args.dataset),
                    output_dir=output_dir,
                    categories=args.categories,
                    task_ids=args.task_ids,
                    verbose=not args.quiet,
                    prompt=prompt_config,
                    runs=run_config,
                )

                runner = BenchmarkRunner(config=config)
                results = runner.run(debug=args.debug)

                output_file = _save_result(results, output_dir, model_name, model_config)

                model_results.append({
                    "strategy": strategy,
                    "system_prompt": system_prompt,
                    "description": desc,
                    "pass_rate": results.pass_rate,
                    "passed": results.passed_tasks,
                    "total": results.completed_tasks,
                    "output_file": str(output_file),
                })

                print(f"  Pass rate: {results.pass_rate:.1%} ({results.passed_tasks}/{results.completed_tasks})")
                print(f"  Saved to: {output_file}")

            all_results.append({
                "model": model_name,
                "model_id": model_config.model_id,
                "results": model_results,
            })

    # Print summary
    print(f"\n\n{'='*70}")
    print("ABLATION STUDY SUMMARY")
    print(f"{'='*70}\n")

    # Create summary table
    header = "| Model | " + " | ".join(c[0][:8] for c in configs) + " |"
    separator = "|" + "---|" * (len(configs) + 1)
    print(header)
    print(separator)

    for model_data in sorted(all_results, key=lambda x: x["model"]):
        row = f"| {model_data['model'][:15]} |"
        for result in model_data["results"]:
            row += f" {result['pass_rate']:.0%} |"
        print(row)

    print()

    # Save ablation summary
    summary_file = output_dir / f"ablation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, "w") as f:
        json.dump({
            "models": models_to_run,
            "configurations": [{"strategy": s, "system_prompt": p, "description": d} for s, p, d in configs],
            "results": all_results,
        }, f, indent=2)
    print(f"Summary saved to: {summary_file}")


def _safe_filename(value: str) -> str:
    """Make a model or variant name safe for an output filename."""
    import re

    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")[:96]
    if safe == value and safe:
        return safe
    return f"{safe or 'model'}-{hashlib.sha256(value.encode()).hexdigest()[:10]}"


def _save_result(
    results: BenchmarkResults, output_dir: Path, name: str, model: ModelConfig,
    instructions: Optional[Instructions] = None,
) -> Path:
    instruction_id = (
        f"{_safe_filename(instructions.name[:48])}-{instructions.sha256[:4]}"
        if instructions and instructions.sha256 else "none"
    )
    stem = (
        f"{_safe_filename(name)}__t-{model.temperature}_"
        f"r-{model.reasoning_effort or 'none'}_i-{instruction_id}"
    )
    while True:
        now = datetime.now()
        output = output_dir / f"{stem}_{now:%Y%m%d_%H%M%S}.json"
        try:
            results.save(output, exclusive=True)
            return output
        except FileExistsError:
            time.sleep(1 - now.microsecond / 1_000_000)


def _run_variant(
    name: str, config: BenchmarkConfig, variant: Variant, warmup_ms: Optional[float], debug: bool,
    concurrency: int = 1, limiter: Optional[threading.Semaphore] = None,
) -> tuple[BenchmarkResults, Path]:
    runner = BenchmarkRunner(config=config)
    model = runner.model_config
    instruction = variant.instructions
    label = config.variant_label
    ignored = [
        key for key in ("temperature", "max_tokens", "timeout", "reasoning_effort", "extra_body")
        if getattr(model, key) is not None and key not in runner.provider.supported_settings
    ]
    display = f"{name} [{label}]" if label else name
    if ignored:
        print(f"{display}: settings ignored by provider: {', '.join(ignored)}", file=sys.stderr)
    settings = {
        "model_name": name,
        "variant": label,
        "temperature": model.temperature,
        "reasoning_effort": model.reasoning_effort,
        "instructions_file": str(instruction.path) if instruction and instruction.path else None,
        "instructions_sha256": instruction.sha256 if instruction else None,
        "base_url": model.base_url if model.provider == ProviderType.LOCAL else None,
        "max_tokens": model.max_tokens,
        "timeout": model.timeout,
        "warmup_ms": warmup_ms,
        "concurrency": concurrency,
        "ignored_settings": ignored,
    }

    def progress(_name, completed, total, passed, status, task_id):
        print(f"[{display}] {completed}/{total} {task_id}: {status} ({passed} passed)",
              flush=True)

    results = runner.run(
        debug=debug, run_settings=settings, verbose=False,
        model_name=name, progress_callback=progress if config.verbose else None,
        stop_on_generation_error=model.provider == ProviderType.LOCAL,
        concurrency=concurrency, limiter=limiter,
    )
    output = _save_result(results, config.output_dir, name, model, instruction)
    print(f"{display}: {results.passed_tasks}/{results.completed_tasks} passed -> {output}",
          flush=True)
    return results, output


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Run quantum katas benchmark")
    parser.add_argument("--model", "-m", nargs="+", help="One or more model keys")
    parser.add_argument("--config", "-c", help="JSON config file with model definitions")
    parser.add_argument(
        "--dataset", default="dataset/qiskit_quantumkatas.jsonl",
        help="Katas JSONL or Qiskit HumanEval JSON dataset path",
    )
    parser.add_argument("--output", "-o", default="results", help="Output directory")
    parser.add_argument("--categories", nargs="+", help="Filter by categories")
    parser.add_argument("--task-ids", nargs="+", help="Filter by task IDs")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress task-by-task output")
    parser.add_argument(
        "--debug", "-d", action="store_true", help="Show raw model responses for failures"
    )
    parser.add_argument(
        "--list-models", "-l", nargs="?", const="__config__", metavar="spark|cloud",
        help="List a named registry (or --config registry) and exit",
    )
    parser.add_argument("--all", action="store_true", help="Run benchmark on all configured models")
    parser.add_argument(
        "--discover", action="store_true",
        help="Add or select models advertised by a local OpenAI-compatible endpoint",
    )
    parser.add_argument(
        "--exclude", nargs="+", default=None, metavar="MODEL",
        help="Model IDs to skip when discovering",
    )
    parser.add_argument(
        "--host",
        help=(
            "Local endpoint host or host:port (default port 4000); "
            "mutually exclusive with --base-url"
        ),
    )
    parser.add_argument(
        "--base-url", help="Full local OpenAI-compatible base URL, e.g. http://host:8000/v1"
    )
    parser.add_argument(
        "--temperature", "-t", nargs="+", type=float, metavar="T",
        help="Temperature setting(s) to sweep; omitted means use each model's config",
    )
    parser.add_argument(
        "--reasoning-effort", "-r", nargs="+", choices=REASONING_EFFORTS,
        help="Reasoning effort(s) to sweep; omitted means use each model's config",
    )
    parser.add_argument(
        "--instructions", "-i", nargs="+", metavar="FILE_OR_NONE",
        help="Markdown instruction file(s) to append to the system prompt; use 'none' for baseline",
    )
    parser.add_argument("--max-tokens", type=int, help="Override the model's max output tokens")
    parser.add_argument("--timeout", type=float, help="Per-request timeout in seconds")
    parser.add_argument(
        "--load-timeout", type=float,
        help="Local model warm-up timeout (default: 900s)",
    )
    parser.add_argument(
        "--concurrency", "-x", type=int,
        help="Max in-flight requests per model, shared by its variants and tasks "
             "(default: the model's 'concurrency' setting, else 1; models stay sequential)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print run plan and request count without calling models",
    )

    parser.add_argument(
        "--prompt-strategy",
        choices=["zero_shot", "few_shot_1", "few_shot_3", "few_shot_5", "chain_of_thought"],
        default="zero_shot",
        help="Prompting strategy (default: zero_shot)",
    )
    parser.add_argument(
        "--system-prompt", nargs="+",
        choices=["default", "minimal", "detailed", "chain_of_thought"],
        help="System prompt variant(s) to sweep (default: default)",
    )
    parser.add_argument(
        "--num-runs", type=int, default=1, help="Number of runs per task (default: 1)"
    )
    parser.add_argument(
        "--aggregate", choices=["majority", "any", "all"], default="majority",
        help="How to aggregate multiple runs (default: majority)",
    )
    parser.add_argument(
        "--ablation", action="store_true", help="Run prompting ablation configurations"
    )
    parser.add_argument(
        "--ablation-strategies", nargs="+",
        choices=["zero_shot", "few_shot_1", "few_shot_3", "few_shot_5", "chain_of_thought"],
        default=None,
    )
    parser.add_argument(
        "--parallel", "-p", type=int, nargs="?", const=0, default=None,
        help="Parallel hosted models only; incompatible with local models and variant sweeps",
    )
    args = parser.parse_args()

    if args.host and args.base_url:
        parser.error("--host and --base-url are mutually exclusive")
    if args.exclude and not args.discover:
        parser.error("--exclude requires --discover")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.num_runs < 1:
        parser.error("--num-runs must be at least 1")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    for timeout in (args.timeout, args.load_timeout):
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            parser.error("Timeouts must be finite and positive")
    if any(not (0 <= value <= 2) for value in args.temperature or []):
        parser.error("Temperature must be between 0 and 2")

    try:
        address = args.host or args.base_url
        endpoint = normalize_base_url(address) if address else None
        if args.config:
            if args.list_models and args.list_models != "__config__":
                parser.error("--list-models REGISTRY cannot be combined with --config")
            models = load_models_from_json(args.config)
        elif args.list_models is not None:
            if args.list_models == "__config__":
                parser.error("--list-models requires spark or cloud unless --config is supplied")
            if args.list_models not in {"spark", "cloud"}:
                parser.error("--list-models must be spark or cloud")
            registry = f"models.{args.list_models}.json"
            models = load_models_from_json(registry)
        elif args.discover:
            models = {}
        elif args.model:
            models = find_models(args.model)
        else:
            models = {}
        if args.discover:
            if any(cfg.provider != ProviderType.LOCAL for cfg in models.values()):
                parser.error("--discover requires a local-only registry")
            configured_url = next(
                (config.base_url for config in models.values() if config.base_url), None
            )
            endpoint = endpoint or local_base_url(configured_url)
            discovered = discover_models(endpoint, os.environ.get("LOCAL_API_KEY"))
            excluded = set(args.exclude or [])
            models = {
                name: cfg for name, cfg in models.items()
                if name not in excluded and cfg.model_id not in excluded
            }
            existing = excluded.union(models, (cfg.model_id for cfg in models.values()))
            for model_id in discovered:
                if model_id not in existing:
                    models[model_id] = ModelConfig(ProviderType.LOCAL, model_id)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    if args.list_models is not None:
        print("Available models:")
        for name in sorted(models):
            cfg = models[name]
            print(f"  {name}: {cfg.provider.value}/{cfg.model_id}")
        return

    if args.all and args.model:
        parser.error("Use either --model or --all, not both")
    if args.all:
        if not (args.config or args.list_models or args.discover):
            parser.error("--all requires --config FILE or --discover")
        models_to_run = list(models)
    elif args.model:
        try:
            if args.config:
                models = resolve_models(args.model, {args.config: models})
            elif args.discover:
                models = resolve_models(args.model, {"discovered endpoint": models})
            models_to_run = list(dict.fromkeys(args.model))
        except ValueError as error:
            parser.error(str(error))
    else:
        parser.error("--model or --all is required")

    if not models_to_run:
        parser.error("No models selected after discovery and exclusions")
    selected = [models[name] for name in models_to_run]
    if (endpoint or args.load_timeout) and any(
        c.provider != ProviderType.LOCAL for c in selected
    ):
        parser.error(
            "Local endpoint options require local-compatible models (--config or --discover)"
        )
    try:
        for name in models_to_run:
            model = models[name]
            base_url = model.base_url
            if model.provider == ProviderType.LOCAL:
                base_url = local_base_url(endpoint or base_url)
            models[name] = replace(
                model, base_url=base_url,
                timeout=args.timeout if args.timeout is not None else model.timeout,
                max_tokens=args.max_tokens if args.max_tokens is not None else model.max_tokens,
            )
    except ValueError as error:
        parser.error(str(error))
    try:
        instructions = load_instructions(args.instructions) if args.instructions else None
    except ValueError as error:
        parser.error(str(error))
    variants = build_variants(
        temperatures=args.temperature,
        reasoning_efforts=args.reasoning_effort,
        instructions=instructions,
        system_prompts=args.system_prompt,
    )

    if args.ablation and (len(variants) != 1 or args.concurrency is not None):
        parser.error("--ablation cannot be combined with variant sweeps or --concurrency")
    local = any(c.provider == ProviderType.LOCAL for c in selected)
    if args.parallel is not None and (
        local or args.parallel < 0 or args.temperature or args.reasoning_effort or instructions
        or args.concurrency is not None or len(variants) > 1 or args.discover or args.dry_run
        or args.max_tokens is not None or args.timeout is not None or len(args.model or []) > 1
    ):
        parser.error("--parallel is for hosted runs only; use --concurrency for local variants")

    dataset = Path(args.dataset)
    try:
        dataset_info = load_dataset(dataset)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Cannot load dataset {dataset}: {error}")
    tasks = [
        task for task in dataset_info.tasks
        if (not args.task_ids or task.task_id in args.task_ids)
        and (not args.categories or task.category in args.categories)
    ]
    if not tasks:
        parser.error("No dataset tasks match the supplied filters")
    if dataset_info.name.startswith("qiskit-humaneval-"):
        strategies = (
            args.ablation_strategies or [item[0] for item in ABLATION_CONFIGS]
            if args.ablation else [args.prompt_strategy]
        )
        if any(strategy.startswith("few_shot_") for strategy in strategies):
            parser.error(
                "Few-shot prompting is not supported for Qiskit HumanEval; "
                "choose zero_shot or chain_of_thought"
            )
    output_dir = Path(args.output)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    run_config = RunConfig(
        num_runs=args.num_runs, aggregate_method=args.aggregate,
        vary_temperature=args.temperature is None,
    )
    if args.parallel is not None:
        if args.ablation:
            run_ablation_study(models_to_run, models, args, output_dir)
            return
        prompt = PromptConfig(
            PromptStrategy(args.prompt_strategy), (args.system_prompt or ["default"])[0]
        )
        with ProcessPoolExecutor(max_workers=args.parallel or len(selected)) as executor:
            futures = [
                executor.submit(
                    run_single_model_benchmark, name, models[name], dataset, output_dir,
                    args.categories, args.task_ids, not args.quiet, None, prompt, run_config,
                )
                for name in models_to_run
            ]
            for future in as_completed(futures):
                name, output, rate = future.result()
                print(f"{name}: {rate:.1%} -> {output}")
        return

    if args.ablation:
        configs = [
            item for item in ABLATION_CONFIGS
            if not args.ablation_strategies or item[0] in args.ablation_strategies
        ]
        jobs = [
            (replace(variants[0], system_prompt=system), strategy, desc)
            for strategy, system, desc in configs
        ]
    else:
        jobs = [(variant, args.prompt_strategy, "") for variant in variants]

    if args.dry_run:
        warmups = sum(c.provider == ProviderType.LOCAL for c in selected)
        print(f"Models (sequential): {', '.join(models_to_run)}")
        print(f"Dataset: {dataset_info.name} (sha256: {dataset_info.sha256})")
        print(f"Variants per model: {len(jobs)}")
        print(f"Tasks per variant: {len(tasks)}; warm-up requests: {warmups}")
        planned = len(jobs) * len(tasks) * args.num_runs * len(selected) + warmups
        print(f"Planned API requests: {planned}")
        for name in models_to_run:
            model = models[name]
            target = f" base_url={model.base_url}" if model.provider == ProviderType.LOCAL else ""
            print(
                f"  {name}: {model.provider.value}/{model.model_id}{target} "
                f"concurrency={args.concurrency or model.concurrency}"
            )
            for variant, strategy, _ in jobs:
                effective_model, effective_prompt = apply_variant(model, PromptConfig(), variant)
                print(
                    f"    {variant.label or 'default'}: temperature={effective_model.temperature}, "
                    f"reasoning_effort={effective_model.reasoning_effort}, "
                    f"system_prompt={effective_prompt.system_prompt}, strategy={strategy}"
                )
        return

    failures: dict[str, str] = {}
    summary: list[tuple[str, str, float, Path]] = []
    ablation_rows = []
    for model_name in models_to_run:
        model_config = models[model_name]
        print(f"\n=== Model {model_name} ({model_config.model_id}) ===", flush=True)
        warmup_ms = None
        if model_config.provider == ProviderType.LOCAL:
            try:
                warmup_config = replace(
                    model_config,
                    max_tokens=1,
                    reasoning_effort=None,
                    timeout=args.load_timeout or 900,
                )
                warmup = create_provider(warmup_config).generate("Reply with OK only.")
                if warmup.error:
                    raise RuntimeError(warmup.error)
                warmup_ms = warmup.latency_ms
                print(f"Model ready (warm-up {warmup_ms / 1000:.1f}s)", flush=True)
            except (RuntimeError, ValueError, OSError, ImportError) as error:
                failures[model_name] = f"Warm-up failed: {error}"
                print(f"{model_name}: {failures[model_name]}", file=sys.stderr, flush=True)
                continue
        model_results = []
        concurrency = args.concurrency or model_config.concurrency
        limiter = threading.BoundedSemaphore(concurrency)
        print(f"Concurrency: {concurrency}", flush=True)
        with ThreadPoolExecutor(max_workers=min(concurrency, len(jobs))) as executor:
            pending = {}
            for variant, strategy, description in jobs:
                model, prompt = apply_variant(
                    model_config, PromptConfig(strategy=PromptStrategy(strategy)), variant,
                )
                label = f"{strategy}_{variant.label}" if args.ablation else variant.label
                config = BenchmarkConfig(
                    model=model, prompt=prompt, dataset_path=dataset, output_dir=output_dir,
                    categories=args.categories, task_ids=args.task_ids, verbose=not args.quiet,
                    variant_label=label, runs=replace(
                        run_config, vary_temperature=run_config.vary_temperature
                        and model.provider != ProviderType.LOCAL,
                    ),
                )
                future = executor.submit(
                    _run_variant, model_name, config, variant, warmup_ms, args.debug,
                    concurrency, limiter,
                )
                pending[future] = label, prompt, description
            for future in as_completed(pending):
                label, prompt, desc = pending[future]
                try:
                    results, output = future.result()
                except (RuntimeError, ValueError, OSError, ImportError) as error:
                    name = f"{model_name} [{label or 'default'}]"
                    failures[name] = str(error)
                    print(f"{name}: FAILED: {error}", file=sys.stderr, flush=True)
                    continue
                summary.append((model_name, label or "default", results.pass_rate, output))
                if args.ablation:
                    model_results.append({
                        "strategy": prompt.strategy.value, "system_prompt": prompt.system_prompt,
                        "description": desc, "pass_rate": results.pass_rate,
                        "passed": results.passed_tasks, "total": results.completed_tasks,
                        "output_file": str(output),
                    })
        if args.ablation:
            ablation_rows.append({
                "model": model_name, "model_id": model_config.model_id, "results": model_results,
            })

    print("\nBenchmark summary")
    for model_name, label, pass_rate, output_file in summary:
        print(f"  {model_name} [{label}]: {pass_rate:.1%} -> {output_file}")
    if args.ablation:
        path = output_dir / f"ablation_summary_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump({
                "models": models_to_run, "results": ablation_rows,
                "configurations": [
                    {"strategy": s, "system_prompt": p, "description": d} for s, p, d in configs
                ],
            }, stream, indent=2)
        print(f"Ablation summary saved to: {path}")
    if failures:
        print("Failed models/variants:")
        for model_name, error in failures.items():
            print(f"  {model_name}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
