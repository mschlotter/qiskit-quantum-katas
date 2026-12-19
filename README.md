# Qiskit Quantum Katas Benchmark

Evaluate language models on Qiskit programming tasks.
The default dataset has 350 tasks translated from Microsoft's [QuantumKatas](https://github.com/microsoft/QuantumKatas) to Qiskit; the two Qiskit HumanEval datasets are supported too.
Each generated solution is run against its task tests in an isolated process.
The focus is local models behind an OpenAI-compatible endpoint; cloud providers are optional.

**Contents:** [Setup](#setup) · [Run](#run-the-benchmark) · [Tasks, settings, instructions](#tasks-settings-and-instructions) · [Results](#evaluate-results) · [Datasets](#datasets) · [Options](#command-line-options) · [Cloud](#cloud-providers) · [Python API](#python-api) · [Citation](#citation-and-license)

## Setup

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # standard packages
uv sync --extra human-eval   # extra packages for the HumanEval datasets
```

Copy `.env.example` to `.env` and set the endpoint (leave `LOCAL_API_KEY` blank if the server has no authentication):

```dotenv
LOCAL_API_KEY=XXXX
LOCAL_BASE_URL=http://localhost:4000/v1
```

The endpoint must expose `/v1/chat/completions` (and `/v1/models` for `--discover`) and is used for all local models.

## Run the benchmark

```bash
# Preview one task without sending a completion
uv run qk-benchmark --model qwen3.8-flash-next --task-ids BasicGates/1.1 --dry-run

# Run it, writing to results/test
uv run qk-benchmark -m qwen3.8-flash-next -o test --task-ids BasicGates/1.1

# Full run with 6 concurrent requests and two temperatures
uv run qk-benchmark -m qwen3.8-flash-next -o quantum-katas -x 6 -t 0.2 1

# A whole registry, with an instruction file
uv run qk-benchmark --config models.spark.json --all -i AGENTS.md
```

- A model found in exactly one `models.*.json` is resolved by key or exact model ID; if it appears in several, pass `--config FILE`.
- `--all` requires `--config FILE` (or `--discover`).
- List a registry with `--list-models spark`, `--list-models cloud`, or `--list-models --config FILE`.

### Discover models

`uv run qk-benchmark --discover --all --dry-run` reads the server's `/v1/models` (`--dry-run` skips only completions).
Add `--config models.spark.json` to combine discovered routes with a registry, and `--exclude MODEL ...` to omit discovered IDs.

### Use another local server

Add a registry file such as `models.my-server.json` (`concurrency` is optional, default `1`):

```json
{
  "my-model": {
    "provider": "local",
    "model_id": "model-name-from-server",
    "temperature": 0.2,
    "max_tokens": 8192,
    "concurrency": 4
  }
}
```

Point `LOCAL_BASE_URL` at the server (e.g. `http://localhost:8080/v1` for llama.cpp, `http://localhost:8000/v1` for vLLM) and run:

```bash
uv run qk-benchmark --config models.my-server.json --model my-model
```

The endpoint is chosen in this order: `--base-url`, the model's `base_url`, `LOCAL_BASE_URL`, then `http://localhost:4000/v1`.
`--base-url` accepts a host, `host:port`, or full URL; the default port is 4000 and `/v1` is added if missing.

## Tasks, settings, and instructions

Options below can be combined in one command.

**Tasks:** `--task-ids BasicGates/1.1` selects single tasks and `--categories BasicGates Superposition` whole categories.
`--dry-run` previews tasks, variants and request counts.

**Settings:** registry entries define temperature, reasoning effort, token limit and concurrency. Override them per run; several values sweep as separate variants:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --temperature 0.2 0.6 --reasoning-effort medium xhigh
```

Reasoning levels are server/model-specific and sent as-is; a server may reject unsupported ones.
Also available: `--max-tokens N` and `--timeout SEC`.
A local model gets one warm-up request before its variants; `--load-timeout` bounds the wait.

**Parallel requests:** each model gets one request at a time by default.
Raise this with `"concurrency": N` in the registry or `--concurrency N` / `-x N` (the CLI wins).
The limit is shared by all tasks and variants of a model; models still run one after another, and results are written in dataset order.
It helps only if the server runs requests in parallel: vLLM batches automatically, llama.cpp needs enough slots (`llama-server -np 4`), and LiteLLM depends on the backend.
Queued requests count against `--timeout`, so raise it if the server queues.
If a local request fails, queued tasks of that variant are cancelled and a checkpoint is written; re-run with `--resume` (optionally with a lower `-x`).

**Instructions:** every task is sent zero-shot with the system prompt `SYSTEM_PROMPT` in [benchmark/config.py](benchmark/config.py).
Markdown files passed to `--instructions` / `-i` (e.g. `AGENTS.md`) are appended to it; each file is a separate variant, and `none` gives the original prompt as baseline:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --instructions none AGENTS.md --output spark-smoke
```

## Evaluate results

```bash
uv run qk-compare --list --results-dir quantum-katas                    # files and pass rates
uv run qk-compare --results-dir quantum-katas                           # compare all completed results
uv run qk-compare --results-dir quantum-katas --output report.md        # save Markdown report
```

Reports show pass rates, confidence intervals, latency (with recorded concurrency, e.g. `28774ms (8x)`) and per-category scores (omit with `--no-categories`).
Model names are shortened to 20 characters, with full names listed below.
The `Dataset` and `Flags` columns show the dataset and variant, e.g. `(katas-e4f2)` and `[t-0.2_i-AGENTS-3e6f]`.
`qk-compare` reads only result JSON files directly inside the selected folder, and excludes checkpoints and summaries from older ablation runs.

### Result files and checkpoints

Result files are named `model__t-0.6_r-medium_i-AGENTS-3e6f_YYYYMMDD_HHMMSS.json`:
`t` is the temperature, `r` the reasoning effort (or `none`), and `i` the instruction file name without extension plus the first four characters of its SHA-256 (or `none`).
Long names are shortened; full settings and the instruction hash stay in the JSON.

Progress is periodically written to checkpoint files, including in-flight tasks when a run stops.
`--resume` continues from matching `checkpoint_<model>.json` files in `--output`, skipping completed tasks.
Resume validates the dataset, model, prompt, generation settings and evaluation timeout; request timeout and concurrency may change.
Older checkpoints without the compatibility fields are rejected; start a fresh run in a new output directory.

### Inspect individual results

Each result JSON holds the run settings and, per task, the generated response and evaluation details.
Incorrect solutions count as failures; generation and evaluation errors are reported separately.
Use `--debug` during a run to print raw responses of failed tasks.
With `jq` (take the filename from `qk-compare --list`):

```bash
result_file=results/spark-smoke/RESULT_FILE.json

# Failed tasks and their errors
jq -r '.results[] | select(.evaluation.passed == false) |
  "\(.task_id): \(.evaluation.error_message // "Incorrect solution")"' "$result_file"

# Generated code of failed tasks
jq -r '.results[] | select(.evaluation.passed == false) |
  "### \(.task_id)\n\(.generation.content)\n"' "$result_file"
```

## Datasets

| Dataset | Tasks | Source | Select with |
|---|---|---|---|
| Quantum Katas (default) | 350 in 26 categories | Bundled: `dataset/qiskit_quantumkatas.jsonl` | `--dataset katas` |
| Qiskit HumanEval, standard | 151 | External checkout | `--dataset hevl1` |
| Qiskit HumanEval, hard | 151 | External checkout | `--dataset hevl2` |

See [dataset/README.md](dataset/README.md) for the Quantum Katas format and details.

### Qiskit HumanEval

The [Qiskit HumanEval](https://github.com/qiskit-community/qiskit-human-eval.git) datasets are not bundled.
Clone them, install the extra (`uv sync --extra human-eval`), and set `QISKIT_HUMAN_EVAL_DIR` to the checkout, in `.env` or the shell.
Use an absolute path; a relative one is resolved from the directory you run the command in.

```bash
export QISKIT_HUMAN_EVAL_DIR=/path/to/qiskit-human-eval

uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset hevl1 --task-ids qiskitHumanEval/0 --output humaneval-standard
```

Both editions have 151 tasks with matching IDs.
The standard edition gives imports and a function signature; the hard edition (`hevl2`) gives a natural-language request.
In both, the model must return complete executable Python code.
IDs in the checkout's `scripts/skip_benchmark.txt` (one per line, `#` for comments) are left out; they are printed at run start and included in the dataset hash, so runs with different skip lists count as different datasets.

Limitations:

- Some tasks need Graphviz or IBM Quantum credentials (and may call remote IBM services), are platform-sensitive, or use random sampling.
- All selected tasks run, including those upstream excludes from CI; missing packages, credentials, or service failures are reported as errors, not skipped.
- Use only trusted datasets: tests execute Python code, and process isolation is not an OS sandbox.

Results record the dataset name and SHA-256 hash.
Use separate output directories and compare only the same dataset, task selection and instructions; `qk-compare` labels dataset versions and warns when identities differ or are missing.

## Command-line options

Run `uv run qk-benchmark --help` or `uv run qk-compare --help` for the full list.

### `qk-benchmark`

| Option | Purpose |
|---|---|
| `-c` / `--config FILE` | Load a model registry |
| `-m` / `--model NAME...` | Select one or more models |
| `-l` / `--list-models` | List `spark` or `cloud`; use `-c FILE` for a custom registry |
| `--all` | Run all models of the selected registry |
| `--discover` / `--exclude MODEL...` | Add models advertised by the endpoint / omit discovered IDs (needs `--discover`) |
| `--base-url HOST[:PORT]` | Override the local endpoint |
| `-d` / `--dataset NAME` | `katas` (default), `hevl1` or `hevl2` |
| `--categories NAME...` / `--task-ids ID...` | Filter tasks |
| `-t` / `--temperature T...` | Sweep temperatures |
| `-r` / `--reasoning-effort LEVEL...` | Sweep reasoning effort |
| `-i` / `--instructions FILE...` | Inject Markdown; `none` for baseline |
| `-x` / `--concurrency N` | Max parallel requests per model |
| `--max-tokens N` | Override output-token limit |
| `--timeout SEC` / `--load-timeout SEC` | Request / local warm-up timeout |
| `-o` / `--output DIR` | Output directory, relative to `results/` |
| `--resume` | Resume from matching checkpoints in `--output` |
| `--dry-run` / `--debug` / `-q` | Preview without completions / show raw failed responses / hide per-task progress |
| `-p` / `--parallel [N]` | Parallel hosted models only; not for local models or sweeps |

### `qk-compare`

| Option | Purpose |
|---|---|
| `--results-dir DIR` | Result folder, relative to `results/` |
| `--list` | Show completed result files with pass rates |
| `-o` / `--output FILE` | Save the report, relative to `--results-dir` |
| `--no-categories` | Omit the per-category table |

## Cloud providers

Optional. `models.cloud.json` has examples for Anthropic, OpenAI, Google, and Qiskit Code Assistant:

```bash
uv run qk-benchmark --list-models cloud
uv run qk-benchmark --model claude-sonnet-4.6
```

Set the provider's key in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `QISKIT_ASSISTANT_TOKEN`); use `--config models.cloud.json` to select the registry explicitly.

## Python API

```python
from benchmark import BenchmarkRunner, get_model_config

runner = BenchmarkRunner(model_config=get_model_config("qwen3.8-flash-next"))
results = runner.run()
results.save("results/qwen3.8-flash-next.json")
```

## Citation and license

If you use this benchmark, cite [Qiskit QuantumKatas](https://arxiv.org/abs/2605.27210):

```bibtex
@article{cruzbenito2026qiskitquantumkatas,
  title={Qiskit QuantumKatas: Adapting Microsoft's Quantum Computing Exercises for LLM Evaluation},
  author={Cruz-Benito, Juan and Faro, Ismael},
  journal={arXiv preprint arXiv:2605.27210},
  year={2026},
  eprint={2605.27210},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2605.27210}
}
```

This work is licensed under [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
