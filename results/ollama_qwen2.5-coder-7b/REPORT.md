# Benchmark results: qwen2.5-coder:7b (80 questions)

| Config | Execution accuracy | 95% CI | Easy | Medium | Hard | Self-repairs | Median s/question |
|---|---|---|---|---|---|---|---|
| raw | **60.0%** | 48.8%–70.0% | 84% | 63% | 32% | 0 | 5.2 |
| semantic | **68.8%** | 58.8%–78.8% | 96% | 73% | 36% | 0 | 3.6 |
| fewshot | **80.0%** | 71.2%–88.8% | 100% | 80% | 60% | 0 | 3.3 |
| full | **83.8%** | 75.0%–91.2% | 100% | 83% | 68% | 3 | 3.7 |
| rules_v2 | **85.0%** | 76.2%–92.5% | 100% | 87% | 68% | 4 | 3.4 |
| v2 | **85.0%** | 76.2%–92.5% | 100% | 87% | 68% | 4 | 6.1 |

## Paired comparisons (exact McNemar test)

| Step | Questions fixed | Questions broken | p-value |
|---|---|---|---|
| raw → semantic | 10 | 3 | 0.0923 |
| semantic → fewshot | 10 | 1 | 0.0117 |
| fewshot → full | 3 | 0 | 0.25 |
| full → rules_v2 | 4 | 3 | 1 |
| rules_v2 → v2 | 0 | 0 | 1 |

## Failure taxonomy (v2)

| Category | Questions |
|---|---|
| wrong_values | 6 |
| wrong_row_count | 6 |
