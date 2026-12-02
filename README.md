# Qiskit Quantum Katas Benchmark

Evaluate language models on Qiskit programming tasks.
The default dataset has 350 tasks translated from Microsoft's [QuantumKatas](https://github.com/microsoft/QuantumKatas) to Qiskit.
The two Qiskit HumanEval datasets are supported as well.
Each generated solution is run against its task tests in an isolated process.
The focus is local models behind an OpenAI-compatible endpoint; cloud providers are optional.

**Contents:** [Installation and setup](#installation-and-setup) · [Datasets](#datasets) · [Run the benchmark](#run-the-benchmark) · [Evaluate results](#evaluate-results) · [Select tasks, settings, and instructions](#select-tasks-settings-and-instructions) · [Commands and switches](#commands-and-switches) · [Cloud providers](#cloud-providers) · [Python API](#python-api) · [Citation](#citation-and-license)

## Installation and setup

### Install

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # standard packages
uv sync --extra human-eval   # extra packages for HumanEval dataset (see below)
```

### Configure the endpoint

Set   endpoint URL and API key in `.env` (copy template `.env.example`):

```dotenv
LOCAL_API_KEY=XXXX
LOCAL_BASE_URL=http://localhost:4000/v1
```

For a server without authentication, leave `LOCAL_API_KEY` blank.
The endpoint must expose `/v1/chat/completions`; `/v1/models` is also needed for `--discover`.
This endpoint is used for all local models.
It can be overridden per model or per run; see [Use another local server](#use-another-local-server).

## Datasets

| Dataset | Tasks | Source | Select with |
|---|---|---|---|
| Quantum Katas (default) | 350 in 26 categories | Bundled: `dataset/qiskit_quantumkatas.jsonl` | `--dataset katas` (default) |
| Qiskit HumanEval, standard | 151 | External checkout | `--dataset hevl1` |
| Qiskit HumanEval, hard | 151 | External checkout | `--dataset hevl2` |

### Quantum Katas

This is the default dataset, so no option is needed.
See [dataset/README.md](dataset/README.md) for its format and details.

### Qiskit HumanEval

The [Qiskit HumanEval](https://github.com/qiskit-community/qiskit-human-eval.git) datasets are not bundled.
Clone them anywhere and install the optional dependencies, then point `QISKIT_HUMAN_EVAL_DIR` at the checkout, either in `.env` (see `.env.example`) or in your shell:

```bash
export QISKIT_HUMAN_EVAL_DIR=/path/to/qiskit-human-eval
```

Use an absolute path: a relative one is resolved from the directory you run the command in.

Select the standard edition with `--dataset hevl1` and the hard edition with `--dataset hevl2`:

```bash
uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset hevl1 --task-ids qiskitHumanEval/0 --output humaneval-standard

uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset hevl2 --task-ids qiskitHumanEval/0 --output humaneval-hard
```

Task IDs listed in the checkout's `scripts/skip_benchmark.txt` (one per line, `#` for comments) are left out of both editions.
The skipped IDs are printed at the start of a run and are included in the recorded dataset hash, so runs with different skip lists are not treated as the same dataset.

Both editions contain 151 tasks with matching IDs.
The standard edition gives imports and a function signature; the hard edition gives a natural-language request.
For both, the runner asks the model for complete executable Python code.

Limitations:

- Some tasks require Graphviz or IBM Quantum credentials and may call remote IBM services; others are platform-sensitive or use random sampling.
- All selected tasks run, including those upstream excludes from CI.
  Missing packages, Graphviz, credentials, or service failures are reported as errors rather than skipped.
- Only use trusted datasets: their tests execute Python code, and process isolation is not an operating-system sandbox.

Results record the dataset name and SHA-256 hash.
Use separate output directories, and compare results only for the same dataset, task selection and instructions.
The comparison report labels dataset versions and warns when dataset identities differ or are missing from older results.

## Run the benchmark

### Preview with a dry run

Start with a dry run of one task to preview the selected model and endpoint without sending a completion:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --dry-run
```

Remove `--dry-run` to run the task.

### Run a model registry

A registry (`models.*.json`) lists models and their run defaults.
The included Spark registry has the seven local Spark routes:

```bash
uv run qk-benchmark --list-models spark
uv run qk-benchmark --config models.spark.json --all --dry-run
uv run qk-benchmark --config models.spark.json --all
```

Models in a registry run one at a time, so local models never compete for memory.
Spark defaults to temperature `0.6` and reasoning effort `medium`; see [Settings](#settings) to override them.

### Use another local server

Add a registry file such as `models.my-server.json`:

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

`concurrency` is optional (default `1`); see [Parallel requests](#parallel-requests).

Set `LOCAL_BASE_URL` to that server.
For example, use `http://localhost:8080/v1` for llama.cpp or `http://localhost:8000/v1` for vLLM.
Then run:

```bash
uv run qk-benchmark --config models.my-server.json --model my-model
```

The URL can instead be set per model with `base_url`.
Use `--base-url` to override it for a run; pass a host, `host:port`, or full URL.
When no port is given, port 4000 is used; `/v1` is added if needed.
The endpoint is selected in this order: CLI option, model `base_url`, `LOCAL_BASE_URL`, then `http://localhost:4000/v1`.

### Select models

If a model is present in exactly one `models.*.json` file, the registry is found automatically by key or exact model ID:

```bash
uv run qk-benchmark --model model-name-from-server
```

If it appears in more than one file, select the intended registry explicitly with `--config FILE`.
To list a registry, use `--list-models spark`, `--list-models cloud`, or `--list-models --config FILE`.
`--all` also requires `--config FILE` (or `--discover`) so the selected set is explicit.

### Discover models

For a server that supports model listing, discovery reads `/v1/models`:

```bash
uv run qk-benchmark --discover --all --dry-run
```

Discovery still makes a request to `/v1/models`; `--dry-run` skips only completion requests.

Add `--config models.spark.json` to combine discovered routes with the Spark registry.
Use `--exclude MODEL ...` to omit discovered IDs.

## Evaluate results

### Output directory

Results and checkpoints go to `results/` by default.
Use `--output DIR` (`-o DIR`) to choose a subfolder of `results/`; absolute paths are used as given.
Choose a separate output directory for each run or sweep.
This keeps reports from mixing results from different experiments:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --output spark-smoke
```

### Result files

Completed result files use this naming format: `model__t-0.6_r-medium_i-AGENTS-3e6f_YYYYMMDD_HHMMSS.json`.

- `t` is the configured temperature.
- `r` is the reasoning effort (or `none`).
- `i` is the instruction file name without its extension plus the first four characters of its SHA-256 (or `none`).

Long names are shortened.
The full settings and instruction hash remain in the JSON.
Existing results keep their original names.
Partial progress is periodically written to checkpoint files.
Pass `--resume` to continue an interrupted run from matching `checkpoint_<model>.json` files in `--output` (completed tasks are skipped; dataset, model, and variant settings must match).
Checkpoints also include completed in-flight tasks when a run stops and are updated at the end of a successful run.
Resume validates the full prompt, generation settings, and evaluation timeout.
Request timeout and concurrency may change on resume.
Older checkpoints without the required compatibility fields are rejected rather than silently mixing results; start a fresh run in a new output directory.
Checkpoints and summary files from older ablation runs are excluded from comparisons.

### Compare results

```bash
# See completed files and their pass rates
uv run qk-compare --list --results-dir spark-smoke

# Compare all completed results in that folder
uv run qk-compare --results-dir spark-smoke

# Save a Markdown report
uv run qk-compare --results-dir spark-smoke \
  --output report.md
```

Comparison reports include overall pass rates, confidence intervals, latency, and per-category scores.
Model names are shortened to 20 characters; full names are listed below when shortened.
The `Dataset` and `Flags` columns show the dataset and run variant, for example `(katas-e4f2)` and `[t-0.2_i-AGENTS-3e6f]`.
Average latency includes the recorded concurrency in parentheses, for example `28774ms (8x)`; older results without concurrency omit it.
The category table stacks model, dataset, and flags in terminal output and in Markdown header cells.
Add `--no-categories` to omit the per-category table.
`qk-compare` reads result JSON files directly inside the selected folder, not nested folders.

### Inspect individual results

Each result JSON includes the run settings and, for each task, the generated response and evaluation details.
With `jq`, list failed tasks and their errors:

```bash
result_file=results/spark-smoke/RESULT_FILE.json

jq -r '.results[] | select(.evaluation.passed == false) |
  "\(.task_id): \(.evaluation.error_message // "Incorrect solution")"' \
  "$result_file"
```

Replace `RESULT_FILE.json` with a completed result filename shown by `qk-compare --list`.

To print the model's generated code for failed tasks:

```bash
jq -r '.results[] | select(.evaluation.passed == false) |
  "### \(.task_id)\n\(.generation.content)\n"' \
  "$result_file"
```

Incorrect solutions count as failures.
Generation and evaluation errors are reported separately.
Use `--debug` during a run to print raw responses for failed tasks.

## Select tasks, settings, and instructions

The examples use a model from the Spark registry.
Combine any of the options below in one command.

### Tasks

Try a single task before a full run:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1
```

Filter by category with `--categories BasicGates Superposition`.
Use `--dry-run` to preview the selected tasks, variants and request counts without sending completions.

### Settings

Registry entries define defaults for temperature, reasoning effort, token limit and concurrency.
Override them for a run; passing several values sweeps them as separate variants:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --temperature 0.2 0.6 --reasoning-effort medium xhigh
```

Reasoning levels are server/model-specific; the runner sends the requested value as-is.
A server may reject unsupported levels.
Other settings are `--max-tokens N` and `--timeout SEC`.

A local model receives one warm-up request before its variants.
`--load-timeout` controls how long the client waits for that warm-up.

#### Parallel requests

By default each model gets one request at a time.
Raise this with `"concurrency": N` in the model's registry entry or with `--concurrency N` (`-x N`) for one run; the CLI value wins.
The limit is shared by all tasks and variants of the same model.
Models still run one after another, so local models never compete for memory.
Results are written in dataset order regardless of completion order.

Parallel requests help only if the server processes them in parallel.
vLLM batches requests automatically.
llama.cpp needs as many slots as requests, e.g. `llama-server -np 4`.
LiteLLM forwards requests, so the backend behind the route decides.
Waiting requests count against `--timeout`; raise it when the server queues.
If a local request fails, queued tasks of that variant are cancelled and a checkpoint is written; re-run with `--resume` (and optionally a lower `-x`) to continue from it.

### Instructions

Every task is sent zero-shot with the same system prompt, `SYSTEM_PROMPT` in [benchmark/config.py](benchmark/config.py).
Markdown files passed to `--instructions` (`-i`) are appended to it, for example an `AGENTS.md`.
Multiple instruction files are separate variants.
Include `none` to compare against the original prompt:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --instructions none AGENTS.md \
  --output spark-smoke
```

The instruction file name and a short hash appear in the result file name.

## Commands and switches

Run `uv run qk-benchmark --help` or `uv run qk-compare --help` for the full option list.

### `qk-benchmark`

Most-used options, with short forms:

| Option | Purpose |
|---|---|
| `-c` / `--config FILE` | Load a model registry |
| `-m` / `--model NAME...` | Select one or more models |
| `-l` / `--list-models` | List `spark` or `cloud`; use `-c FILE` for a custom registry |
| `-t` / `--temperature T...` | Sweep temperature values |
| `-r` / `--reasoning-effort LEVEL...` | Sweep reasoning effort values |
| `-i` / `--instructions FILE...` | Inject Markdown; use `none` for baseline |
| `-x` / `--concurrency N` | Max parallel requests per model |
| `-o` / `--output DIR` | Benchmark output directory, relative to `results/` |
| `-q` / `--quiet` | Hide per-task progress |
| `-d` / `--dataset NAME` | Choose the dataset: `katas` (default), `hevl1` or `hevl2` |

Other switches:

| Option | Purpose |
|---|---|
| `--all` | Run all models from the selected registry |
| `--discover` | Add/select models advertised by the local endpoint |
| `--exclude MODEL...` | Omit discovered model IDs; requires `--discover` |
| `--base-url HOST[:PORT]` | Override the local endpoint |
| `--categories NAME...` / `--task-ids ID...` | Filter the tasks to run |
| `--debug` | Show raw generated responses for failed tasks |
| `--dry-run` | Preview the run without sending completion requests |
| `--resume` | Resume from matching `checkpoint_<model>.json` files in `--output` |
| `--max-tokens N` | Override the model's output-token limit |
| `--timeout SEC` / `--load-timeout SEC` | Set request or local warm-up timeout |
| `--parallel [N]` / `-p` | Parallel hosted models only; not for local models or sweeps |

### `qk-compare`

| Option | Purpose |
|---|---|
| `--results-dir DIR` | Result folder to inspect, relative to `results/` |
| `--list` | Show completed result files with pass rates |
| `-o` / `--output FILE` | Save the comparison report, relative to `--results-dir` |
| `--no-categories` | Omit the per-category table |

## Cloud providers

Cloud access is optional.
The `models.cloud.json` registry contains examples for Anthropic, OpenAI, Google, and Qiskit Code Assistant:

```bash
uv run qk-benchmark --list-models cloud
uv run qk-benchmark --model claude-sonnet-4.6
```

The second command resolves the model from its unique registry entry.
Set the provider's API key in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `QISKIT_ASSISTANT_TOKEN`), or choose a registry explicitly with `--config models.cloud.json`.

## Python API

```python
from benchmark import BenchmarkRunner, get_model_config

runner = BenchmarkRunner(model_config=get_model_config("qwen3.8-flash-next"))
results = runner.run()
results.save("results/qwen3.8-flash-next.json")
```

## Citation and license

The Quantum Katas dataset is described in [dataset/README.md](dataset/README.md).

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
