# Qiskit Quantum Katas Benchmark

Evaluate language models on 350 quantum programming tasks translated from Microsoft's
[QuantumKatas](https://github.com/microsoft/QuantumKatas) to Qiskit. Each generated
solution is run against its task tests in an isolated process.

## Install

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Run a local model

Any server exposing an OpenAI-compatible Chat Completions API works: for example,
LiteLLM on a Spark, llama.cpp on Windows, or vLLM in WSL. Set one shared endpoint
and key in `.env`:

```bash
cp .env.example .env
```

```dotenv
LOCAL_API_KEY=sk-litellm
LOCAL_BASE_URL=http://localhost:4000/v1
```

Use the URL and key expected by your server. For a server without authentication,
leave `LOCAL_API_KEY` blank. The endpoint must expose `/v1/chat/completions`;
`/v1/models` is also needed for `--discover`.

The included Spark registry has the seven local Spark routes and their run defaults:

```bash
uv run qk-benchmark --list-models spark
uv run qk-benchmark --config models.spark.json --all --dry-run
uv run qk-benchmark --config models.spark.json --all
```

Models in a local registry run one at a time. Spark defaults to temperature `0.6`
and reasoning effort `medium`. Override either setting for a run:

```bash
uv run qk-benchmark --config models.spark.json \
  --model qwen3.8-flash-next --temperature 0.2 --reasoning-effort xhigh
```

Reasoning levels are server/model-specific; the runner sends the requested value
as-is. A server may reject unsupported levels.

### Use another local server

Add a registry file such as `models.my-server.json`:

```json
{
  "my-model": {
    "provider": "local",
    "model_id": "model-name-from-server",
    "temperature": 0.2,
    "max_tokens": 8192
  }
}
```

Set `LOCAL_BASE_URL` to that server, for example
`http://localhost:8080/v1` for llama.cpp or `http://localhost:8000/v1` for vLLM.
Then run:

```bash
uv run qk-benchmark --config models.my-server.json --model my-model
```

The URL can instead be set per model with `base_url`. `--host HOST` is a shortcut
for a host using port 4000; `--base-url URL` accepts a complete URL.

If a model is present in exactly one `models.*.json` file, the registry is found
automatically by key or exact model ID:

```bash
uv run qk-benchmark --model model-name-from-server
```

If it appears in more than one file, select the intended registry explicitly with
`--config FILE`. To list a registry, use `--list-models spark`, `--list-models cloud`,
or `--list-models --config FILE`. `--all` also requires `--config FILE` (or
`--discover`) so the selected set is explicit.

For a server that supports model listing, discovery reads `/v1/models`:

```bash
uv run qk-benchmark --discover --all --dry-run
```

Add `--config models.spark.json` to combine discovered routes with the Spark
registry. Use `--exclude MODEL ...` to omit discovered IDs.

## Select tasks, settings, and instructions

Try a single task before a full run:

```bash
uv run qk-benchmark --model model-name-from-server --task-ids BasicGates/1.1
```

Filter by category with `--categories BasicGates Superposition`. Markdown files
passed to `--instructions` are appended to the system prompt. Multiple instruction
files are separate variants; include `none` to compare against the original prompt:

```bash
uv run qk-benchmark --config models.spark.json --model qwen3.8-flash-next \
  --task-ids BasicGates/1.1 --temperature 0.2 0.6 \
  --reasoning-effort low medium xhigh --instructions none AGENTS.md \
  --concurrency 2 --output results/spark-smoke
```

`--concurrency` runs settings variants of the same model concurrently; it never
runs two local models at once. `--dry-run` previews variants and request counts
without sending completions. A local model receives one warm-up request before its
variants; `--load-timeout` controls how long the client waits for that warm-up.

## Results

Results and checkpoints are saved under `results/` by default. Keep the output
directory used by a run when listing or comparing its results:

```bash
uv run qk-compare --list --results-dir results/spark-smoke
uv run qk-compare --results-dir results/spark-smoke
```

Use `--quiet` to hide per-task progress and `--debug` to print generated responses
for failed tasks. Incorrect solutions are scored as failures; connection or
generation errors are reported separately.

## Cloud providers

Cloud access is optional. The `models.cloud.json` registry contains examples for
Anthropic, OpenAI, Google, and Qiskit Code Assistant:

```bash
uv run qk-benchmark --list-models cloud
uv run qk-benchmark --model claude-sonnet-4.6
```

The second command resolves the model from its unique registry entry. Set the
provider's API key in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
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

The dataset contains 350 tasks across 26 categories. See [dataset/README.md](dataset/README.md)
for its format and details.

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

This work is licensed under
[CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
