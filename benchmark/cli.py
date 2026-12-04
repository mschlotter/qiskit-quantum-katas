"""Command-line interface for running the benchmark (``qk-benchmark``)."""

import math
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .config import (
    REASONING_EFFORTS,
    BenchmarkConfig,
    ModelConfig,
    PromptConfig,
    ProviderType,
    find_models,
    load_models_from_json,
    resolve_models,
    resolve_results_path,
)
from .dataset import DATASET_CHOICES, HUMAN_EVAL_ENV, load_dataset, resolve_dataset
from .endpoints import discover_models, local_base_url, normalize_base_url
from .models import create_provider
from .runner import BenchmarkResults, BenchmarkRunner, save_result
from .variants import Variant, apply_variant, build_variants, load_instructions


def run_single_model_benchmark(
    model_name: str, config: BenchmarkConfig,
) -> tuple[str, Path, float]:
    """Run one model to completion in its own process (used by --parallel)."""
    runner = BenchmarkRunner(config=config)
    results = runner.run(verbose=config.verbose, model_name=model_name)
    output_file = save_result(results, config.output_dir, model_name, config.model)
    return model_name, output_file, results.pass_rate


def _run_variant(
    name: str, config: BenchmarkConfig, variant: Variant, warmup_ms: Optional[float], debug: bool,
    concurrency: int = 1, limiter: Optional[threading.Semaphore] = None,
    resume: bool = False,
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
        concurrency=concurrency, limiter=limiter, resume=resume,
        instructions=instruction,
    )
    output = save_result(results, config.output_dir, name, model, instruction)
    print(f"{display}: {results.passed_tasks}/{results.completed_tasks} passed -> {output}",
          flush=True)
    return results, output


def build_parser():
    """Build the qk-benchmark argument parser."""
    import argparse

    parser = argparse.ArgumentParser(description="Run quantum katas benchmark")
    parser.add_argument("--model", "-m", nargs="+", help="One or more model keys")
    parser.add_argument("--config", "-c", help="JSON config file with model definitions")
    parser.add_argument(
        "--dataset", "-d", choices=DATASET_CHOICES, default="katas",
        help=(
            "katas (bundled), hevl1 (HumanEval standard) or hevl2 (HumanEval hard); "
            f"hevl1/hevl2 need {HUMAN_EVAL_ENV} and honor its scripts/skip_benchmark.txt"
        ),
    )
    parser.add_argument(
        "--output", "-o", default=".", metavar="DIR",
        help="Output directory, relative to the results folder (default: the results folder)",
    )
    parser.add_argument("--categories", nargs="+", help="Filter by categories")
    parser.add_argument("--task-ids", nargs="+", help="Filter by task IDs")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress task-by-task output")
    parser.add_argument(
        "--debug", action="store_true", help="Show raw model responses for failures"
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
        "--base-url",
        help=(
            "Local endpoint host, host:port, or full URL; defaults to port 4000 "
            "and adds /v1 when needed"
        ),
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
        "--resume", action="store_true",
        help="Resume from existing checkpoint_<model>.json files in --output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print run plan and request count without calling models",
    )
    parser.add_argument(
        "--parallel", "-p", type=int, nargs="?", const=0, default=None,
        help="Parallel hosted models only; incompatible with local models and variant sweeps",
    )
    return parser


def _validate_numeric_args(parser, args):
    if args.exclude and not args.discover:
        parser.error("--exclude requires --discover")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    for timeout in (args.timeout, args.load_timeout):
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            parser.error("Timeouts must be finite and positive")
    if any(not (0 <= value <= 2) for value in args.temperature or []):
        parser.error("Temperature must be between 0 and 2")


def _load_registry(parser, args):
    """Load the model registry (and discovered models) requested on the command line."""
    try:
        endpoint = normalize_base_url(args.base_url) if args.base_url else None
        if args.config:
            if args.list_models and args.list_models != "__config__":
                parser.error("--list-models REGISTRY cannot be combined with --config")
            models = load_models_from_json(args.config)
        elif args.list_models is not None:
            if args.list_models == "__config__":
                parser.error("--list-models requires spark or cloud unless --config is supplied")
            if args.list_models not in {"spark", "cloud"}:
                parser.error("--list-models must be spark or cloud")
            models = load_models_from_json(f"models.{args.list_models}.json")
        elif args.discover:
            models = {}
        elif args.model:
            models = find_models(args.model)
        else:
            models = {}
        if args.discover:
            models, endpoint = _discover(parser, args, models, endpoint)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return models, endpoint


def _discover(parser, args, models, endpoint):
    if any(cfg.provider != ProviderType.LOCAL for cfg in models.values()):
        parser.error("--discover requires a local-only registry")
    configured_url = next((config.base_url for config in models.values() if config.base_url), None)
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
    return models, endpoint


def _select_models(parser, args, models):
    """Return (model registry, names of the models to run)."""
    if args.all and args.model:
        parser.error("Use either --model or --all, not both")
    if args.all:
        if not (args.config or args.list_models or args.discover):
            parser.error("--all requires --config FILE or --discover")
        names = list(models)
    elif args.model:
        try:
            if args.config:
                models = resolve_models(args.model, {args.config: models})
            elif args.discover:
                models = resolve_models(args.model, {"discovered endpoint": models})
            names = list(dict.fromkeys(args.model))
        except ValueError as error:
            parser.error(str(error))
    else:
        parser.error("--model or --all is required")
    if not names:
        parser.error("No models selected after discovery and exclusions")
    return models, names


def _apply_overrides(parser, args, models, names, endpoint):
    """Apply --base-url, --timeout and --max-tokens to the selected models."""
    selected = [models[name] for name in names]
    if (endpoint or args.load_timeout) and any(c.provider != ProviderType.LOCAL for c in selected):
        parser.error(
            "Local endpoint options require local-compatible models (--config or --discover)"
        )
    try:
        for name in names:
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


def _check_parallel(parser, args, selected, instructions, variants):
    local = any(c.provider == ProviderType.LOCAL for c in selected)
    if args.parallel is not None and (
        local or args.parallel < 0 or args.temperature or args.reasoning_effort or instructions
        or args.concurrency is not None or len(variants) > 1 or args.discover or args.dry_run
        or args.max_tokens is not None or args.timeout is not None or len(args.model or []) > 1
        or args.resume
    ):
        parser.error("--parallel is for hosted runs only; use --concurrency for local variants")


def _load_tasks(parser, args):
    """Resolve and load the dataset; return (path, skip IDs, dataset, filtered tasks)."""
    try:
        path, skip_ids = resolve_dataset(args.dataset)
        dataset = load_dataset(path, skip_ids)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Cannot load dataset {args.dataset}: {error}")
    if dataset.skipped:
        print(f"Skipping {len(dataset.skipped)} task(s) from skip_benchmark.txt: "
              f"{', '.join(dataset.skipped)}", flush=True)
    tasks = [
        task for task in dataset.tasks
        if (not args.task_ids or task.task_id in args.task_ids)
        and (not args.categories or task.category in args.categories)
    ]
    if not tasks:
        parser.error("No dataset tasks match the supplied filters")
    return path, skip_ids, dataset, tasks


def _print_dry_run(args, models, names, variants, dataset, tasks):
    selected = [models[name] for name in names]
    warmups = sum(c.provider == ProviderType.LOCAL for c in selected)
    print(f"Models (sequential): {', '.join(names)}")
    print(f"Dataset: {dataset.name} (sha256: {dataset.sha256})")
    print(f"Variants per model: {len(variants)}")
    print(f"Tasks per variant: {len(tasks)}; warm-up requests: {warmups}")
    print(f"Planned API requests: {len(variants) * len(tasks) * len(selected) + warmups}")
    for name in names:
        model = models[name]
        target = f" base_url={model.base_url}" if model.provider == ProviderType.LOCAL else ""
        print(
            f"  {name}: {model.provider.value}/{model.model_id}{target} "
            f"concurrency={args.concurrency or model.concurrency}"
        )
        for variant in variants:
            effective_model, _ = apply_variant(model, PromptConfig(), variant)
            print(
                f"    {variant.label or 'default'}: temperature={effective_model.temperature}, "
                f"reasoning_effort={effective_model.reasoning_effort}"
            )


def _run_parallel(args, models, names, base_config):
    """Run each hosted model in its own process."""
    with ProcessPoolExecutor(max_workers=args.parallel or len(names)) as executor:
        futures = [
            executor.submit(
                run_single_model_benchmark, name, replace(base_config, model=models[name]),
            )
            for name in names
        ]
        for future in as_completed(futures):
            name, output, rate = future.result()
            print(f"{name}: {rate:.1%} -> {output}")


def _warm_up(model_config, load_timeout):
    """Send one tiny request so a local model is loaded; return its latency in ms."""
    warmup_config = replace(
        model_config, max_tokens=1, reasoning_effort=None, timeout=load_timeout or 900,
    )
    warmup = create_provider(warmup_config).generate("Reply with OK only.")
    if warmup.error:
        raise RuntimeError(warmup.error)
    return warmup.latency_ms


def _run_model(args, model_name, model_config, variants, base_config, failures, summary):
    """Warm up (if local) and run every variant of one model."""
    print(f"\n=== Model {model_name} ({model_config.model_id}) ===", flush=True)
    warmup_ms = None
    if model_config.provider == ProviderType.LOCAL:
        try:
            warmup_ms = _warm_up(model_config, args.load_timeout)
            print(f"Model ready (warm-up {warmup_ms / 1000:.1f}s)", flush=True)
        except (RuntimeError, ValueError, OSError, ImportError) as error:
            failures[model_name] = f"Warm-up failed: {error}"
            print(f"{model_name}: {failures[model_name]}", file=sys.stderr, flush=True)
            return
    concurrency = args.concurrency or model_config.concurrency
    limiter = threading.BoundedSemaphore(concurrency)
    print(f"Concurrency: {concurrency}", flush=True)
    with ThreadPoolExecutor(max_workers=min(concurrency, len(variants))) as executor:
        pending = {}
        for variant in variants:
            model, prompt = apply_variant(model_config, PromptConfig(), variant)
            config = replace(
                base_config, model=model, prompt=prompt, variant_label=variant.label,
            )
            future = executor.submit(
                _run_variant, model_name, config, variant, warmup_ms, args.debug,
                concurrency, limiter, args.resume,
            )
            pending[future] = variant.label
        for future in as_completed(pending):
            label = pending[future]
            try:
                results, output = future.result()
            except (RuntimeError, ValueError, OSError, ImportError) as error:
                name = f"{model_name} [{label or 'default'}]"
                failures[name] = str(error)
                print(f"{name}: FAILED: {error}", file=sys.stderr, flush=True)
                continue
            summary.append((model_name, label or "default", results.pass_rate, output))


def main():
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    _validate_numeric_args(parser, args)
    models, endpoint = _load_registry(parser, args)

    if args.list_models is not None:
        print("Available models:")
        for name in sorted(models):
            print(f"  {name}: {models[name].provider.value}/{models[name].model_id}")
        return

    models, names = _select_models(parser, args, models)
    _apply_overrides(parser, args, models, names, endpoint)
    selected = [models[name] for name in names]
    try:
        instructions = load_instructions(args.instructions) if args.instructions else None
    except ValueError as error:
        parser.error(str(error))
    variants = build_variants(
        temperatures=args.temperature,
        reasoning_efforts=args.reasoning_effort,
        instructions=instructions,
    )
    _check_parallel(parser, args, selected, instructions, variants)

    dataset_path, skip_ids, dataset, tasks = _load_tasks(parser, args)
    output_dir = resolve_results_path(args.output)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    base_config = BenchmarkConfig(
        model=selected[0], dataset_path=dataset_path, output_dir=output_dir,
        categories=args.categories, task_ids=args.task_ids, verbose=not args.quiet,
        skip_task_ids=skip_ids,
    )

    if args.parallel is not None:
        _run_parallel(args, models, names, base_config)
        return
    if args.dry_run:
        _print_dry_run(args, models, names, variants, dataset, tasks)
        return

    failures: dict[str, str] = {}
    summary: list[tuple[str, str, float, Path]] = []
    for model_name in names:
        _run_model(args, model_name, models[model_name], variants, base_config, failures, summary)

    print("\nBenchmark summary")
    for model_name, label, pass_rate, output_file in summary:
        print(f"  {model_name} [{label}]: {pass_rate:.1%} -> {output_file}")
    if failures:
        print("Failed models/variants:")
        for model_name, error in failures.items():
            print(f"  {model_name}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
