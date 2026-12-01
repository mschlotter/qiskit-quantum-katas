# Qiskit Quantum Katas Benchmark

Evaluate language models on 350 quantum programming tasks translated from
Microsoft's [QuantumKatas](https://github.com/microsoft/QuantumKatas) to Qiskit.
Each generated solution is run against its task tests in an isolated process.
The runner also supports the two Qiskit HumanEval datasets from a separate checkout.

## Install

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Run a local model

Any server exposing an OpenAI-compatible Chat Completions API works.
Examples include LiteLLM on a Spark, llama.cpp on Windows, or vLLM in WSL.
Set one shared endpoint and key in `.env`:

```bash
cp .env.example .env
```

```dotenv
LOCAL_API_KEY=XXXX
LOCAL_BASE_URL=http://localhost:4000/v1
```

Use the URL and key expected by your server.
For a server without authentication, leave `LOCAL_API_KEY` blank.
The endpoint must expose `/v1/chat/completions`; `/v1/models` is also needed for
`--discover`.

Start with a dry run of one task to preview the selected model and endpoint
without sending a completion:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --dry-run
```

Remove `--dry-run` to run the task.

The included Spark registry has the seven local Spark routes and their run
defaults:

```bash
uv run qk-benchmark --list-models spark
uv run qk-benchmark --config models.spark.json --all --dry-run
uv run qk-benchmark --config models.spark.json --all
```

Models in a local registry run one at a time.
Spark defaults to temperature `0.6` and reasoning effort `medium`.
Override either setting for a run:

```bash
uv run qk-benchmark --config models.spark.json \
  --model qwen3.8-flash-next --temperature 0.2 --reasoning-effort xhigh
```

Reasoning levels are server/model-specific; the runner sends the requested
value as-is. A server may reject unsupported levels.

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

`concurrency` is optional (default `1`); see
[Parallel requests](#parallel-requests).

Set `LOCAL_BASE_URL` to that server.
For example, use `http://localhost:8080/v1` for llama.cpp or
`http://localhost:8000/v1` for vLLM.
Then run:

```bash
uv run qk-benchmark --config models.my-server.json --model my-model
```

The URL can instead be set per model with `base_url`.
`--host HOST` is a shortcut for a host using port 4000.
`--base-url URL` accepts a complete URL.
`--host` and `--base-url` cannot be used together.
The endpoint is selected in this order: CLI option, model `base_url`,
`LOCAL_BASE_URL`, then `http://localhost:4000/v1`.

If a model is present in exactly one `models.*.json` file, the registry is
found automatically by key or exact model ID:

```bash
uv run qk-benchmark --model model-name-from-server
```

If it appears in more than one file, select the intended registry explicitly
with `--config FILE`.
To list a registry, use `--list-models spark`, `--list-models cloud`, or
`--list-models --config FILE`.
`--all` also requires `--config FILE` (or `--discover`) so the selected set is
explicit.

For a server that supports model listing, discovery reads `/v1/models`:

```bash
uv run qk-benchmark --discover --all --dry-run
```

Discovery still makes a request to `/v1/models`; `--dry-run` skips only
completion requests.

Add `--config models.spark.json` to combine discovered routes with the Spark
registry.
Use `--exclude MODEL ...` to omit discovered IDs.

## Commands and switches

Run `uv run qk-benchmark --help` or `uv run qk-compare --help` for the full
option list. The most-used benchmark options have short forms:

| Option |  Purpose |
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

Other useful `qk-benchmark` switches:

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

`qk-compare` accepts `--results-dir DIR` to choose which run folder to inspect.
Use `--list` to show completed result files with pass rates.
Use `--output FILE` (or `-o FILE`) to save the comparison report.
Use `--no-categories` to omit the per-category table.

## Select tasks, settings, and instructions

Try a single task before a full run.
This example uses a model from the Spark registry:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1
```

Filter by category with `--categories BasicGates Superposition`.
Markdown files passed to `--instructions` are appended to the system prompt.
Multiple instruction files are separate variants.
Include `none` to compare against the original prompt:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --temperature 0.2 0.6 \
  --reasoning-effort low medium xhigh --instructions none AGENTS.md \
  --concurrency 2 --output results/spark-smoke
```

`--concurrency 2` allows two requests to that model at once.
`--dry-run` previews variants and request counts without sending completions.
A local model receives one warm-up request before its variants.
`--load-timeout` controls how long the client waits for that warm-up.

### Parallel requests

By default each model gets one request at a time.
Raise this with `"concurrency": N` in the model's registry entry or with
`--concurrency N` (`-x N`) for one run; the CLI value wins.
The limit is shared by all tasks and variants of the same model.
Models still run one after another, so local models never compete for memory.
Results are written in dataset order regardless of completion order.

Parallel requests help only if the server processes them in parallel.
vLLM batches requests automatically.
llama.cpp needs as many slots as requests, e.g. `llama-server -np 4`.
LiteLLM forwards requests, so the backend behind the route decides.
Waiting requests count against `--timeout`; raise it when the server queues.
If a local request fails, queued tasks of that variant are cancelled and a
checkpoint is written.

## Qiskit HumanEval datasets

The Qiskit HumanEval datasets
are separate from Quantum Katas and are not bundled here.
Use a local checkout and install the optional dependencies:

```bash
uv sync --extra human-eval
```

From this repository, select either dataset using its path:

```bash
uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset ../qiskit-human-eval/dataset/dataset_qiskit_test_human_eval.json \
  --task-ids qiskitHumanEval/0 --output results/humaneval-standard

uv run --extra human-eval qk-benchmark --model qwen3.8-flash-next \
  --dataset ../qiskit-human-eval/dataset/dataset_qiskit_test_human_eval_hard.json \
  --task-ids qiskitHumanEval/0 --output results/humaneval-hard
```

Both editions contain 151 tasks with matching IDs.
The standard edition gives imports and a function signature; the hard edition
gives a natural-language request.
For both, the runner asks the model for complete executable Python code.
Few-shot strategies are not supported for these datasets; an ablation must
explicitly select non-few-shot strategies, for example
`--ablation --ablation-strategies zero_shot chain_of_thought`.

Some tasks require Graphviz or IBM Quantum credentials and may call remote IBM
services; others are platform-sensitive or use random sampling.
All selected tasks run, including those upstream excludes from CI.
Missing packages, Graphviz, credentials, or service failures are reported as
errors rather than skipped.
Only use trusted datasets: their tests execute Python code, and process
isolation is not an operating-system sandbox.

Results record the dataset name and SHA-256 hash.
Use separate output directories and compare results only for the same dataset,
task selection and prompting strategy.
The comparison report labels dataset versions and warns when dataset identities
differ or are missing from older results.

## Results

Results and checkpoints go to `results/` by default.
Use `--output DIR` to choose another directory.
Choose a separate output directory for each run or sweep.
This keeps reports from mixing results from different experiments:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --output results/spark-smoke
```

Completed result files use this naming format:
`model__t-0.6_r-medium_i-AGENTS-3e6f_YYYYMMDD_HHMMSS.json`.
`t` is the configured temperature.
`r` is the reasoning effort (or `none`).
`i` is the instruction file name without its extension plus the first four
characters of its SHA-256 (or `none`).
Long names are shortened.
The full settings and instruction hash remain in the JSON.
Existing results keep their original names.
Partial progress is periodically written to checkpoint files.
Checkpoints are not resumable.
Checkpoints and ablation summary files are excluded from comparisons.

```bash
# See completed files and their pass rates
uv run qk-compare --list --results-dir results/spark-smoke

# Compare all completed results in that folder
uv run qk-compare --results-dir results/spark-smoke

# Save a Markdown report, optionally without the category breakdown
uv run qk-compare --results-dir results/spark-smoke \
  --output results/spark-smoke/report.md
```

Comparison reports include overall pass rates, confidence intervals, latency,
and per-category scores.
`qk-compare` reads result JSON files directly inside the selected folder, not
nested folders.
Each result JSON includes run settings and each task's generated response and
evaluation details.
With `jq`, list failed tasks and their errors:

```bash
result_file=results/spark-smoke/RESULT_FILE.json

jq -r '.results[] | select(.evaluation.passed == false) |
  "\(.task_id): \(.evaluation.error_message // "Incorrect solution")"' \
  "$result_file"
```

Replace `RESULT_FILE.json` with a completed result filename shown by
`qk-compare --list`.

To print the model's generated code for failed tasks:

```bash
jq -r '.results[] | select(.evaluation.passed == false) |
  "### \(.task_id)\n\(.generation.content)\n"' \
  "$result_file"
```

Incorrect solutions count as failures.
Generation and evaluation errors are reported separately.
Use `--debug` during a run to print raw responses for failed tasks.

## Cloud providers

Cloud access is optional.
The `models.cloud.json` registry contains examples for Anthropic, OpenAI,
Google, and Qiskit Code Assistant:

```bash
uv run qk-benchmark --list-models cloud
uv run qk-benchmark --model claude-sonnet-4.6
```

The second command resolves the model from its unique registry entry.
Set the provider's API key in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`GOOGLE_API_KEY`, or `QISKIT_ASSISTANT_TOKEN`), or choose a registry explicitly
with `--config models.cloud.json`.

## Python API

```python
from benchmark import BenchmarkRunner, get_model_config

runner = BenchmarkRunner(model_config=get_model_config("qwen3.8-flash-next"))
results = runner.run()
results.save("results/qwen3.8-flash-next.json")
```

## Dataset and citation

The dataset contains 350 tasks across 26 categories.
See [dataset/README.md](dataset/README.md) for its format and details.

If you use this benchmark, cite
[Qiskit QuantumKatas](https://arxiv.org/abs/2605.27210):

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

This work is licensed under
[CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
