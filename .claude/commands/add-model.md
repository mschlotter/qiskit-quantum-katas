Add a model to a registry selected by the user.

## Arguments

$ARGUMENTS

## Instructions

1. If the user names a file, inspect it. Otherwise ask whether the model belongs in
   `models.spark.json`, `models.cloud.json`, or a new `models.<name>.json`.
2. Use `"provider": "local"` for any local OpenAI-compatible server (LiteLLM,
   llama.cpp, vLLM, or another compatible endpoint). Use `anthropic`, `openai`,
   `google`, or `qiskit_assistant` for their direct cloud providers.
3. Keep credentials out of JSON. Local servers use `LOCAL_API_KEY` and
   `LOCAL_BASE_URL`; cloud providers use their provider-specific API-key variable.
4. Inspect the selected file, avoid overwriting an existing key without asking,
   show the proposed JSON entry, and wait for confirmation before editing.
5. After adding it, verify the registry parses and give the user the corresponding
   `uv run qk-benchmark --config FILE --model NAME` command.
