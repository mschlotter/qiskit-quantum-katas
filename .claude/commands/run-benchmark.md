Run the Qiskit Quantum Katas benchmark for the requested model or registry.

## Arguments

$ARGUMENTS

## Instructions

- For one model, use `uv run qk-benchmark --model NAME`; registry keys and exact
  model IDs are resolved automatically when the match is unique.
- If a model is ambiguous, ask which file to use, then pass `--config FILE`.
- For local models, use `provider: local` and set `LOCAL_BASE_URL` and
  `LOCAL_API_KEY` for the OpenAI-compatible server. Use `--discover` only when
  `/v1/models` is supported.
- For all models in a registry, name the file explicitly:
  `uv run qk-benchmark --config FILE --all`.
- Local routes run sequentially. `--concurrency` only runs variants of the same
  model concurrently.
- Suggest `--dry-run` before large runs. Keep API keys out of commands and output.
- If a custom `--output DIR` is used, pass the same directory to
  `qk-compare --results-dir DIR`.
