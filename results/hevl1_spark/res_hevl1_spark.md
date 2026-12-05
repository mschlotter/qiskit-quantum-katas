# Model Comparison

## Overall Results

| Model                | Pass Rate | 95% CI         | Passed | Failed | Errors | Avg Latency   | Dataset      | Flags    |
|----------------------|-----------|----------------|--------|--------|--------|---------------|--------------|----------|
| qwen3.8-flash-next   | 61.3%     | [53.3%, 68.8%] | 92     | 0      | 58     | 62992ms (8x)  | (hevl1-2493) |          |
| muse-glimmer-30b     | 56.0%     | [48.0%, 63.7%] | 84     | 0      | 66     | 109600ms (8x) | (hevl1-2493) | [i-none] |
| qwen3.8-27b          | 50.7%     | [42.7%, 58.6%] | 76     | 0      | 74     | 73730ms (8x)  | (hevl1-2493) | [i-none] |

## Results by Category

| Category<br><br> | muse-glimmer-30b<br>(hevl1-2493)<br>[i-none] | qwen3.8-27b<br>(hevl1-2493)<br>[i-none] | qwen3.8-flash-next<br>(hevl1-2493)<br>- |
|------------------|----------------------------------------------|-----------------------------------------|-----------------------------------------|
| qiskitHumanEval  | 56% (84/150)                                 | 51% (76/150)                            | 61% (92/150)                            |