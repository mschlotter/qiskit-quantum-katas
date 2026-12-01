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
| Quantum Katas (default) | 350 in 26 categories | Bundled: `dataset/qiskit_quantumkatas.jsonl` | Nothing (default) |
| Qiskit HumanEval, standard | 151 | External checkout | `--dataset FILE` |
| Qiskit HumanEval, hard | 151 | External checkout | `--dataset FILE` |

### Quantum Katas

This is the default dataset, so no option is needed.
See [dataset/README.md](dataset/README.md) for its format and details.

### Qiskit HumanEval

The [Qiskit HumanEval](https://github.com/qiskit-community/qiskit-human-eval.git) datasets are not bundled.
Clone them next to this repository and install the optional dependencies.

Then select either edition by file path:

```bash
uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset ../qiskit-human-eval/dataset/dataset_qiskit_test_human_eval.json \
  --task-ids qiskitHumanEval/0 --output results/humaneval-standard

uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset ../qiskit-human-eval/dataset/dataset_qiskit_test_human_eval_hard.json \
  --task-ids qiskitHumanEval/0 --output results/humaneval-hard
```

Both editions contain 151 tasks with matching IDs.
The standard edition gives imports and a function signature; the hard edition gives a natural-language request.
For both, the runner asks the model for complete executable Python code.

Limitations:

- Few-shot strategies are not supported for these datasets.
  An ablation must select non-few-shot strategies, for example `--ablation --ablation-strategies zero_shot chain_of_thought`.
- Some tasks require Graphviz or IBM Quantum credentials and may call remote IBM services; others are platform-sensitive or use random sampling.
- All selected tasks run, including those upstream excludes from CI.
  Missing packages, Graphviz, credentials, or service failures are reported as errors rather than skipped.
- Only use trusted datasets: their tests execute Python code, and process isolation is not an operating-system sandbox.

Results record the dataset name and SHA-256 hash.
Use separate output directories, and compare results only for the same dataset, task selection and prompting strategy.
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
`--host HOST` is a shortcut for a host using port 4000.
`--base-url URL` accepts a complete URL.
`--host` and `--base-url` cannot be used together.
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
Use `--output DIR` (`-o DIR`) to choose another directory.
Choose a separate output directory for each run or sweep.
This keeps reports from mixing results from different experiments:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --output results/spark-smoke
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
Checkpoints are not resumable.
Checkpoints and ablation summary files are excluded from comparisons.

### Compare results

```bash
# See completed files and their pass rates
uv run qk-compare --list --results-dir results/spark-smoke

# Compare all completed results in that folder
uv run qk-compare --results-dir results/spark-smoke

# Save a Markdown report
uv run qk-compare --results-dir results/spark-smoke \
  --output results/spark-smoke/report.md
```

Comparison reports include overall pass rates, confidence intervals, latency, and per-category scores.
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
Other settings are `--max-tokens N`, `--timeout SEC`, `--num-runs N` (with `--aggregate MODE`), `--prompt-strategy NAME` and `--system-prompt NAME...`.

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
If a local request fails, queued tasks of that variant are cancelled and a checkpoint is written.

### Instructions

Markdown files passed to `--instructions` (`-i`) are appended to the system prompt, for example an `AGENTS.md`.
Multiple instruction files are separate variants.
Include `none` to compare against the original prompt:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --instructions none AGENTS.md \
  --output results/spark-smoke
```

The instruction file name and a short hash appear in the result file name.

### Prompt ablations

`--ablation` runs seven configurations: three zero-shot variants, three few-shot variants, and one chain-of-thought variant.
The zero-shot variants use the default, minimal, and detailed system prompts.
The few-shot variants use the default system prompt with 1, 3, or 5 examples.
The chain-of-thought variant uses its own system prompt.
Use `--ablation-strategies` to select strategy names such as `zero_shot` or `chain_of_thought`; selecting `zero_shot` runs all three zero-shot variants.

The full system prompt text is defined in [benchmark/config.py](benchmark/config.py) under `SYSTEM_PROMPTS`.
The ablation combinations and their descriptions are listed in [benchmark/runner.py](benchmark/runner.py) under `ABLATION_CONFIGS`.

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
| `-o` / `--output DIR` | Choose the benchmark output directory |
| `-q` / `--quiet` | Hide per-task progress |
| `-d` / `--debug` | Show raw generated responses for failed tasks |

Other switches:

| Option | Purpose |
|---|---|
| `--all` | Run all models from the selected registry |
| `--discover` | Add/select models advertised by the local endpoint |
| `--exclude MODEL...` | Omit discovered model IDs; requires `--discover` |
| `--host HOST[:PORT]` / `--base-url URL` | Override the local endpoint |
| `--categories NAME...` / `--task-ids ID...` | Filter the tasks to run |
| `--dataset FILE` | Use a different task dataset |
| `--dry-run` | Preview the run without sending completion requests |
| `--max-tokens N` | Override the model's output-token limit |
| `--timeout SEC` / `--load-timeout SEC` | Set request or local warm-up timeout |
| `--num-runs N` / `--aggregate MODE` | Repeat tasks and choose an aggregation mode |
| `--prompt-strategy NAME` / `--system-prompt NAME...` | Select or sweep prompt styles |
| `--ablation [--ablation-strategies NAME...]` | Run selected built-in prompt ablations |
| `--parallel [N]` / `-p` | Parallel hosted models only; not for local models or sweeps |

### `qk-compare`

| Option | Purpose |
|---|---|
| `--results-dir DIR` | Result folder to inspect |
| `--list` | Show completed result files with pass rates |
| `-o` / `--output FILE` | Save the comparison report |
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
