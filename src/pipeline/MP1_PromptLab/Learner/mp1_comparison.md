# MP1 comparison summary

| strategy | Accuracy (mean of 3) | Parse rate | Judge score | Total cost ($) | Latency p50 (s) |
|---|---:|---:|---:|---:|---:|
| cot | 2.600 | 1.000 | 3.100 | 0.000 | 1.499 |
| few_shot | 2.900 | 1.000 | 3.200 | 0.001 | 1.596 |
| structured | 2.800 | 1.000 | 3.200 | 0.000 | 1.585 |
| zero_shot | 2.700 | 1.000 | 3.000 | 0.000 | 1.734 |

Notes:
- All four strategies parsed every snippet successfully.
- Few-shot had the highest mean accuracy, while costs stayed minimal across all strategies.
- The difference between strategies is small; the main win was in structured output and example guidance rather than raw latency or price.
