# Evaluation results

22 answerable and 8 near-miss questions. Values are means with 95% bootstrap confidence intervals.

| Pipeline | Accuracy | Lenient accuracy | Over-refusal | Correct refusal (near-miss) | Evidence recall | LLM calls | Tokens | Latency p50 / p90 |
|---|---|---|---|---|---|---|---|---|
| naive | 81.8% [63.6, 95.5] | 86.4% [72.7, 97.7] | 4.5% [0.0, 13.6] | 100.0% [100.0, 100.0] | 45.5% [22.7, 68.2] | 1.00 | 1715 | 4.7 s / 6.7 s |
| hybrid | 81.8% [63.6, 95.5] | 86.4% [72.7, 97.7] | 0.0% [0.0, 0.0] | 87.5% [62.5, 100.0] | 90.9% [77.3, 100.0] | 1.00 | 1707 | 5.1 s / 7.9 s |
| hybrid+grade | 72.7% [54.5, 90.9] | 75.0% [56.8, 90.9] | 9.1% [0.0, 22.7] | 75.0% [37.5, 100.0] | 45.5% [22.7, 63.6] | 1.93 | 2523 | 6.8 s / 8.5 s |
| agentic | 72.7% [54.5, 90.9] | 77.3% [59.1, 93.2] | 9.1% [0.0, 22.7] | 87.5% [62.5, 100.0] | 50.0% [27.3, 72.7] | 2.10 | 2686 | 6.2 s / 8.6 s |

## Paired differences vs naive (same questions, 95% CI)

| Pipeline | Accuracy | Over-refusal | Correct refusal |
|---|---|---|---|
| hybrid | +0.0 pts [-18.2, +22.7] | -4.5 pts [-13.6, +0.0] | -12.5 pts [-37.5, +0.0] |
| hybrid+grade | -9.1 pts [-31.8, +18.2] | +4.5 pts [-9.1, +22.7] | -25.0 pts [-62.5, +0.0] |
| agentic | -9.1 pts [-31.8, +18.2] | +4.5 pts [-9.1, +22.7] | -12.5 pts [-37.5, +0.0] |

\* the 95% CI excludes zero.
