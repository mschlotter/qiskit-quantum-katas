Run the benchmark for a specific model, constructing the correct `qk-benchmark` command with all needed flags.

## Arguments

$ARGUMENTS

The user provides:
- **Model name** (required): A key from the selected registry or a discovered LiteLLM route
- Optional flags (these map to the actual `qk-benchmark` CLI flags):
  - `--strategy` or `--prompt-strategy`: `zero_shot|few_shot_1|few_shot_3|few_shot_5|chain_of_thought` (CLI flag: `--prompt-strategy`)
  - `--system-prompt default|minimal|detailed|chain_of_thought`
  - `--categories CATEGORY1 CATEGORY2 ...` to run only specific categories
  - `--task-ids TASK1 TASK2 ...` to run specific tasks
  - `--ablation` to run all 7 prompting strategy combinations
  - `--parallel [N]` for hosted runs only, not for Spark
  - `--num-runs N` for multiple runs per task (for statistical analysis)
  - `--temperature T [T ...]` to sweep temperatures
  - `--reasoning-effort none|minimal|low|medium|high|xhigh [..]` to sweep reasoning effort (supported levels depend on the model)
  - `--instructions FILE [FILE ...]` to inject Markdown instructions (`none` adds a baseline)
  - `--concurrency N` to run variants of one model concurrently (models remain sequential)
  - `--host HOST` or `--base-url URL` to override the LiteLLM endpoint
  - `--dry-run` to preview variants and request count
  - `--aggregate majority|any|all` for multi-run aggregation
  - `--debug` / `-d` to show raw responses for failures
  - `--quiet` / `-q` to suppress per-task output

## Instructions

1. Verify the name in the selected registry: `models.spark.json` for Spark, `models.json` otherwise. Use `--discover --list-models` for live LiteLLM routes. An explicit `--config` replaces the default registry.

2. Display the model configuration:
   ```
   Model: {model_name}
   Provider: {provider}
   Model ID: {model_id}
   Base URL: {base_url or "default"}
   ```

3. Construct the `uv run qk-benchmark` command. Start with:
   ```
   uv run qk-benchmark --model {model_name}
   ```
   For Spark local models, use `--config models.spark.json`; models must run sequentially.
   Do not add `--parallel`. A per-model failure is reported and the runner continues with
   the next model. The injected instruction text is appended to the system prompt.
   Add any optional flags the user specified, mapping `--strategy` to the CLI's `--prompt-strategy` flag. If no strategy is specified, the default is `zero_shot` with `default` system prompt.

4. Show the constructed command to the user and ask for confirmation before running:
   ```
   Command to run:
     uv run qk-benchmark --model {model_name} --prompt-strategy zero_shot --system-prompt default

   This will evaluate {model_name} on 350 tasks (or N if categories filtered).
   Proceed? (The user will confirm or modify)
   ```

5. Execute the command. Monitor the output and relay progress updates to the user.

6. When complete, summarize:
   ```
   Benchmark Complete
   ===================
   Model: {model_name}
   Pass Rate: XX.X% (NNN/350)
   Failed: NN, Errors: NN
   Duration: Xm Ys
   Results saved to: results/{filename}.json
   ```

7. If the benchmark fails (e.g., API key missing, model unreachable), diagnose the error:
   - Missing API key: suggest checking `.env` file and the provider-specific env var (see `benchmark/config.py` for the mapping)
   - Connection error: suggest checking `base_url` in `models.json` and network connectivity
   - Rate limiting (429 errors): the benchmark already has built-in retry with exponential backoff (3 retries by default). If it's still failing, suggest running on a subset with `--categories` to reduce total requests, or waiting and retrying later
