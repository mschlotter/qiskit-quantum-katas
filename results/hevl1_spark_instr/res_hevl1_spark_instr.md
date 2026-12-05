# Model Comparison

## Overall Results

| Model                | Pass Rate | 95% CI         | Passed | Failed | Errors | Avg Latency   | Dataset      | Flags           |
|----------------------|-----------|----------------|--------|--------|--------|---------------|--------------|-----------------|
| qwen3.8-flash-next   | 64.7%     | [56.7%, 71.9%] | 97     | 0      | 53     | 74635ms (8x)  | (hevl1-2493) | [i-AGENTS-3e6f] |
| muse-glimmer-30b     | 56.0%     | [48.0%, 63.7%] | 84     | 0      | 66     | 125378ms (8x) | (hevl1-2493) | [i-AGENTS-3e6f] |
| qwen3.8-27b          | 50.0%     | [42.1%, 57.9%] | 75     | 0      | 75     | 82659ms (8x)  | (hevl1-2493) | [i-AGENTS-3e6f] |

## Results by Category

| Category<br><br> | muse-glimmer-30b<br>(hevl1-2493)<br>[i-AGENTS-3e6f] | qwen3.8-27b<br>(hevl1-2493)<br>[i-AGENTS-3e6f] | qwen3.8-flash-next<br>(hevl1-2493)<br>[i-AGENTS-3e6f] |
|------------------|-----------------------------------------------------|------------------------------------------------|-------------------------------------------------------|
| qiskitHumanEval  | 56% (84/150)                                        | 50% (75/150)                                   | 65% (97/150)                                          |