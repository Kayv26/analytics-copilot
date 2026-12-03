# Benchmark results: qwen2.5-coder:7b (24 questions)

| Config | Execution accuracy | 95% CI | Easy | Medium | Hard | Self-repairs | Median s/question |
|---|---|---|---|---|---|---|---|
| raw | **62.5%** | 45.8%–83.3% | 100% | 56% | 44% | 0 | 3.9 |
| semantic | **62.5%** | 41.7%–83.3% | 100% | 67% | 33% | 0 | 3.9 |
| fewshot | **75.0%** | 58.3%–91.7% | 100% | 78% | 56% | 0 | 3.7 |
| full | **75.0%** | 58.3%–91.7% | 100% | 78% | 56% | 0 | 4.1 |
| rules_v2 | **75.0%** | 58.3%–91.7% | 100% | 78% | 56% | 1 | 3.8 |
| v2 | **75.0%** | 58.3%–91.7% | 100% | 78% | 56% | 1 | 6.3 |

## Paired comparisons (exact McNemar test)

| Step | Questions fixed | Questions broken | p-value |
|---|---|---|---|
| raw → semantic | 1 | 1 | 1 |
| semantic → fewshot | 4 | 1 | 0.375 |
| fewshot → full | 0 | 0 | 1 |
| full → rules_v2 | 0 | 0 | 1 |
| rules_v2 → v2 | 0 | 0 | 1 |

## Failure taxonomy (v2)

| Category | Questions |
|---|---|
| wrong_values | 4 |
| wrong_row_count | 2 |
