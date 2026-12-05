# Model Comparison

## Overall Results

| Model                | Pass Rate | 95% CI         | Passed | Failed | Errors | Avg Latency   | Dataset      | Flags    |
|----------------------|-----------|----------------|--------|--------|--------|---------------|--------------|----------|
| qwen3.8-flash-next   | 41.3%     | [33.8%, 49.3%] | 62     | 0      | 88     | 71763ms (8x)  | (hevl2-b61c) |          |
| muse-glimmer-30b     | 39.3%     | [31.9%, 47.3%] | 59     | 0      | 91     | 104884ms (8x) | (hevl2-b61c) | [i-none] |
| qwen3.8-27b          | 35.3%     | [28.1%, 43.3%] | 53     | 0      | 97     | 83366ms (8x)  | (hevl2-b61c) | [i-none] |

## Results by Category

| Category<br><br> | muse-glimmer-30b<br>(hevl2-b61c)<br>[i-none] | qwen3.8-27b<br>(hevl2-b61c)<br>[i-none] | qwen3.8-flash-next<br>(hevl2-b61c)<br>- |
|------------------|----------------------------------------------|-----------------------------------------|-----------------------------------------|
| qiskitHumanEval  | 39% (59/150)                                 | 35% (53/150)                            | 41% (62/150)                            |