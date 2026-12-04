# CLAUDE.md

Agent-facing guide for this repo. User-facing docs: [README.md](README.md). Dataset invariants: [dataset/MAINTAINERS_NOTES.md](dataset/MAINTAINERS_NOTES.md).

## What this repo is

Benchmark harness that evaluates LLMs on 350 Qiskit-translated Quantum Katas tasks across 26 categories. Dataset is JSONL; harness runs each task's generated code against a paired test function and scores pass/fail with optional multi-run aggregation. Prompts are zero-shot with one fixed system prompt plus optional instruction files.

## Layout

- [benchmark/](benchmark/) — harness package (installed as `benchmark`)
  - [config.py](benchmark/config.py) — `ModelConfig`, `ProviderType`, `SYSTEM_PROMPT`, JSON model loading
  - [models.py](benchmark/models.py) — clients for direct cloud APIs and local OpenAI-compatible APIs
  - [runner.py](benchmark/runner.py) — `BenchmarkRunner`, checkpoints, result saving
  - [cli.py](benchmark/cli.py) — `qk-benchmark` CLI (`main()`)
  - [dataset.py](benchmark/dataset.py) — dataset loading, `hevl1`/`hevl2` resolution, skip list
  - [variants.py](benchmark/variants.py) — per-model setting sweeps and instruction-file injection
  - [endpoints.py](benchmark/endpoints.py) — local endpoint URL normalization and model discovery
  - [evaluator.py](benchmark/evaluator.py) — code extraction + test execution with a timeout
  - [isolation.py](benchmark/isolation.py) — isolated grader: the candidate runs in its own process and never sees the test or decides the verdict. Don't move the candidate back into the test's process (see issue #6)
  - [reporter.py](benchmark/reporter.py) — `qk-compare` CLI, Wilson CIs, markdown reports
- [dataset/qiskit_quantumkatas.jsonl](dataset/qiskit_quantumkatas.jsonl) — 350 tasks, one per line
- [models.spark.json](models.spark.json) and [models.cloud.json](models.cloud.json) — example model registries
- [results/](results/) — result JSON and checkpoints, grouped by the selected output directory
- [scripts/run_benchmark.py](scripts/run_benchmark.py) — Python API example

## Tooling

- Python **3.10+**, managed with **uv** (never pip into the system env). Run everything via `uv run …`.
- Lint/format: `ruff` (config in [pyproject.toml](pyproject.toml), line length 100).
- Tests: `pytest` (testpaths = `tests`, currently minimal).
- CLI entry points (from `pyproject.toml`): `qk-benchmark`, `qk-compare`.

## Common commands

```bash
uv sync                                              # install deps
uv run qk-benchmark --list-models spark              # list Spark models
uv run qk-benchmark --list-models cloud              # list cloud examples
uv run qk-benchmark --model claude-sonnet-4.6       # full 350-task run
uv run qk-benchmark --model X --task-ids BasicGates/1.1  # single task (fast iteration)
uv run qk-benchmark --all                            # all configured models sequentially
uv run qk-benchmark --config models.spark.json --all # local Spark models (sequential)
uv run qk-benchmark --config models.spark.json --all --dry-run
uv run qk-compare                                    # compare existing results/
```

Dataset validation: skill `/validate-dataset` (runs every canonical solution against its own test; all 350 must pass).

## Dataset invariants — do not "fix" without reading the maintainers' notes

1. **Six tasks have trivial-looking solutions that are correct by construction** (identity oracles, classical CHSH, `|0⟩_L = |000⟩`, etc.). Listed in [dataset/MAINTAINERS_NOTES.md](dataset/MAINTAINERS_NOTES.md). Any stub-probe audit will flag them — leave them alone.
2. **Five prompt stubs end with typed returns** (`return False`, `return (x1, x2, x3)`, etc.) to signal return shape. Don't normalize to `pass`.
3. **Preserve unicode math notation** in prompts and docs: `|ψ⟩`, `α`, `β`, `⊗`, `√`. Never ASCII-transliterate. If you see mojibake or `\\u27e9` escapes, decode to the real glyph — that's the "fix."
4. **`entry_point` is not unique** across tasks (e.g. `bell_state` appears in multiple). Always key by `task_id`.
5. Task schema: `{task_id, prompt, canonical_solution, test, entry_point}`. Tests call `entry_point` against a freshly built `QuantumCircuit`.

## Harness conventions

- **Provider selection** is keyed by `ProviderType` enum in [config.py](benchmark/config.py). All local OpenAI-compatible servers use `local`; cloud APIs use their provider-specific clients.
- **Local OpenAI-compatible servers** all use `provider: "local"`; their base URLs are normalized to `/v1`.
- Spark local-model runs use `models.spark.json`; exclusive model groups require models to run one after another. `--concurrency` is only for variants of the current model. Avoid `--parallel` for local routes.
- Optional OpenAI-compatible settings (`reasoning_effort`, `timeout`, `extra_body`) are sent only when configured. The `Provider.supported_settings` set is used to report settings ignored by a provider.
- Prompt instructions from `--instructions` are appended to the system prompt. Result JSON records the active variant settings and the instruction file's SHA-256; variant suffixes distinguish result and checkpoint files.
- **Custom `headers` in model config**: values are env-var *names*, resolved at request time (see README "Custom Headers").
- **One attempt per task** — each task is generated and graded once per variant; there is no repeat/aggregation mode.
- **Temperatures** per model live in its registry; some reasoning models require `temperature=1.0` — don't silently normalize.
- **`--parallel`** runs each hosted model in its own worker process. Don't assume shared state.
- **Checkpoints** — pass `--resume` to reuse completed tasks from matching `checkpoint_<model>__t-<temp>_r-<effort>_i-<instructions>.json` files in the output directory. Full compatibility metadata is required; older checkpoints are rejected. Without `--resume`, a fresh run starts.
- **Evaluator sandboxing** uses `multiprocessing` with captured stdout — don't replace with `exec()` in-process, you'll leak state between tasks.

## API keys / env

Loaded from `.env` via `python-dotenv` at CLI startup. Variables: `LOCAL_API_KEY`, `LOCAL_BASE_URL`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `QISKIT_ASSISTANT_TOKEN`, and `QISKIT_HUMAN_EVAL_DIR` (qiskit-human-eval checkout, needed for `--dataset hevl1`/`hevl2`). Never commit `.env` or API keys; never add them to a registry.

## When editing

- Prefer small, surgical edits. Don't refactor provider code broadly — providers are intentionally parallel/duplicative for isolation.
- When touching the dataset JSONL, validate afterward (`/validate-dataset`) before committing; a broken canonical solution silently poisons the benchmark.
- Result JSONs are large and numerous — don't pretty-print or mass-rewrite them.
- The `paper/` LaTeX is independent; code changes don't require paper updates.

## License

CC-BY-NC-SA-4.0. Derived from Microsoft's QuantumKatas.
