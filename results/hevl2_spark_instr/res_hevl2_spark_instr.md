# Model Comparison

## Overall Results

| Model                | Pass Rate | 95% CI         | Passed | Failed | Errors | Avg Latency   | Dataset      | Flags           |
|----------------------|-----------|----------------|--------|--------|--------|---------------|--------------|-----------------|
| qwen3.8-flash-next   | 43.3%     | [35.7%, 51.3%] | 65     | 0      | 85     | 100631ms (8x) | (hevl2-b61c) | [i-AGENTS-3e6f] |
| muse-glimmer-30b     | 40.7%     | [33.1%, 48.7%] | 61     | 0      | 89     | 138899ms (8x) | (hevl2-b61c) | [i-AGENTS-3e6f] |
| qwen3.8-27b          | 40.0%     | [32.5%, 48.0%] | 60     | 0      | 90     | 89254ms (8x)  | (hevl2-b61c) | [i-AGENTS-3e6f] |

## Results by Category

| Category<br><br> | muse-glimmer-30b<br>(hevl2-b61c)<br>[i-AGENTS-3e6f] | qwen3.8-27b<br>(hevl2-b61c)<br>[i-AGENTS-3e6f] | qwen3.8-flash-next<br>(hevl2-b61c)<br>[i-AGENTS-3e6f] |
|------------------|-----------------------------------------------------|------------------------------------------------|-------------------------------------------------------|
| qiskitHumanEval  | 41% (61/150)                                        | 40% (60/150)                                   | 43% (65/150)                                          |