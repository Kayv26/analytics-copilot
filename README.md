# Analytics Copilot: an evaluated text-to-SQL agent for a real e-commerce warehouse

Ask a business question in plain English. The agent writes DuckDB SQL against the
[Olist warehouse](https://github.com/Kayv26/olist-analytics) (99K orders, 7 tables), checks
that the query is read-only, runs it, repairs its own errors and explains the result.
It runs **fully locally and for free** on a 7B open model (Qwen2.5-Coder via Ollama, 8 GB GPU),
with an optional Claude backend. The same tools are exposed as an **MCP server**,
so Claude Desktop, Claude Code or any MCP client can query the warehouse safely.

The point of the project is the evaluation as much as the agent. Every component is a switch,
and each one is measured on a hand-built benchmark with a held-out set, confidence intervals
and paired significance tests.

![Streamlit demo: question, plain-English answer, generated SQL and result](docs/demo.jpg)

## Results

![Accuracy of each pipeline stage on the dev and held-out sets](docs/ablation.png)

| Stage (cumulative) | Dev set, 80 questions | Held-out set, 24 questions | Queries that crashed (dev) |
|---|---|---|---|
| Schema only | 60.0% (95% CI 48.8–70.0) | 62.5% (45.8–83.3) | 16 |
| + Semantic layer (business rules, column docs, join paths) | 68.8% (58.8–78.8) | 62.5% (41.7–83.3) | 8 |
| + Few-shot examples (TF-IDF retrieved, 3 per question) | 80.0% (71.2–88.8) | 75.0% (58.3–91.7) | 5 |
| **+ Self-repair (error fed back, up to 2 retries) = shipped agent** | **83.8% (75.0–91.2)** | **75.0% (58.3–91.7)** | **0** |

*Execution accuracy = the query's result matches the gold query's result (column order and
names ignored, 2-decimal float tolerance, row order checked only when the question asks for an
ordering). Easy / medium / hard on dev for the shipped agent: 100% / 83% / 68%. Median latency
3.7 s per question on a laptop RTX 4060.*

**What the numbers say**

- **Few-shot examples are the biggest single gain:** +10 fixed vs 1 broken on dev, exact
  McNemar p = 0.012. They are the only step that is significant on its own at n = 80.
- **Self-repair removes crashes, not wrong logic.** It took SQL errors from 5 to 0
  (3 questions rescued, 0 broken). Every remaining failure is a query that runs but answers
  the wrong thing.
- **The held-out set is ~9 points lower than dev** (75.0% vs 83.8%). This is the honest
  generalisation number: those 24 questions were written after the dev results were known,
  and nothing was tuned on them.
- **The semantic layer helps on dev (+9) but not on held-out (+0).** With n = 24 the
  intervals are wide (±20 points), so this is "not shown to help", not "shown not to help".

## How it works

```mermaid
flowchart LR
    Q[Business question] --> R[Retrieve 3 similar<br/>worked examples]
    R --> P[Prompt: schema + semantic layer<br/>+ examples + question]
    P --> L[LLM writes SQL]
    L --> G{AST safety guard}
    G -- rejected --> F[Error message<br/>fed back]
    G -- ok --> X[(DuckDB<br/>read-only)]
    X -- error / timeout --> F
    F --> L
    X -- rows --> N[LLM explains<br/>the result]
    N --> A[Answer + SQL + table + chart]
```

| Component | File | What it does |
|---|---|---|
| Semantic layer | `copilot/semantic.yaml` | Business rules a schema can't express: a valid order excludes cancelled ones; GMV = items + freight; customers are `customer_unique_id`, not the per-order `customer_id`; months come from `purchase_month`. Plus a description of every table and column, and the join paths. |
| Few-shot retrieval | `copilot/agent.py`, `copilot/examples.yaml` | 16 worked question→SQL examples; the 3 most similar (TF-IDF, word 1-2 grams) are shown to the model. A test enforces that no example is a near-duplicate of any benchmark question (cosine < 0.9). |
| Safety guard | `copilot/guard.py` | Parses the SQL into an AST with `sqlglot`. It allows exactly one statement, only SELECT / set operations, and only the 7 allow-listed tables. It blocks file and network functions (`read_csv`, `read_parquet`, `glob`, …) and schema-qualified names. CTE names are resolved, so `WITH x AS (...) SELECT * FROM x` passes. |
| Executor | `copilot/executor.py` | The DuckDB connection is opened `read_only` with `enable_external_access = false`, a 20 s timeout (interrupt) and a 10K-row cap. This is defence in depth: even a query that got past the guard could not write anything or read files. |
| Self-repair | `copilot/agent.py` | Guard rejections and database errors go back to the model verbatim, with up to 2 retries. |
| Model backends | `copilot/llm.py` | Ollama (default, free, local) or Claude via the Anthropic SDK. Both run at temperature 0 with a fixed seed so benchmark runs are reproducible. |

## Using it

**Streamlit demo:** `streamlit run app.py`. It shows the answer, the SQL, the self-repair
trace if any, the result table and an automatic chart.

**MCP server:** `python mcp_server.py` (stdio). Tools:

| Tool | Purpose |
|---|---|
| `list_tables` | Tables with their grain and description |
| `describe_table` | Column documentation plus the business rules |
| `run_sql` | Run one read-only SELECT through the same guard and read-only executor. Rejections come back as a clear tool error the calling agent can act on. |
| `ask` | The full agent: question → SQL → result → explanation |

Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "olist-analytics": {
      "command": "python",
      "args": ["C:/path/to/analytics-copilot/mcp_server.py"],
      "env": {"OLIST_DB": "C:/path/to/olist-analytics/olist.duckdb"}
    }
  }
}
```

## Evaluation design

- **Benchmark** (`evals/questions.yaml`): 80 business questions (25 easy, 30 medium,
  25 hard: window functions, cohorts, Pareto cuts, period-over-period). Each has a
  hand-written gold query. `evals/check_gold.py` runs every gold query and fails on errors,
  empty results or **ties at a top-N cut-off**, which would make the right answer ambiguous.
- **Held-out set** (`evals/heldout.yaml`): 24 more questions written *after* the first dev run
  and *before* any agent changes. Writing it caught a leak: one held-out question was
  word-for-word one of the few-shot examples, and another was a near-paraphrase. Both were
  replaced, and the leakage test now covers both sets.
- **Comparator** (`copilot/compare.py`): it matches result columns as multisets, so aliases and
  column order don't matter and extra columns are allowed. It then compares rows as a multiset,
  or in order when the question asks for an order.
- **Statistics:** bootstrap 95% CIs (4,000 resamples) and an exact McNemar test on paired
  per-question outcomes between consecutive stages.
- **Reproducible:** temperature 0 and a fixed seed. Runs are resumable (`runs.jsonl`), and
  every per-question result is committed under `results/`.

## Iteration log: what I tried and what didn't work

1. **Benchmark fixes after v1.** I reviewed every v1 failure by hand. Two questions were
   genuinely ambiguous: "for customers in SP, RJ and MG" could mean one figure or one per state,
   and "order items" could mean with or without the valid-order rule. I reworded them and
   re-ran only those two. The original-wording runs are kept in
   `results/.../runs_v1_original_wording.jsonl`.
2. **v2 rules (`copilot/semantic_v2_rules.yaml`).** These are seven general analytics conventions
   distilled from the v1 failures: "items sold = COUNT(*) of order_items", "compute
   month-over-month changes over the full series, then filter", and so on. Dev: +4 fixed, −3 broken
   (85.0%, p = 1.0). **Held-out: 0 fixed, 0 broken.** They did not generalise, so they are
   **not** in the shipped agent (config `rules_v2`, off by default).
3. **Result self-check (config `v2`).** After a query runs, the model sees its own first rows and may
   correct the query. Across 104 questions it never changed a single query: the 7B model
   approved its own result every time. It costs about 2.7 s extra per question for nothing, so it is off.
   It would be worth re-testing with a stronger model.

## Failure analysis (shipped agent, held-out set)

| Question | What went wrong | Type |
|---|---|---|
| x10 late vs on-time review score | Returned one row with two columns instead of two rows. **The answer is correct.** | Layout (the scorer is strict about shape) |
| x11 top categories by GMV | Joined order-level `gmv` onto items, which counts an order's GMV once per item | Join fan-out |
| x19 sellers by review score | Added a valid-order filter that wasn't asked for, and joined reviews per item | Over-filtering |
| x20 median delivery by state | Applied `HAVING COUNT(*) >= 2000` per (state, day) instead of per state | Aggregation grain |
| x21 first-time-customer share | Counted "customers whose first order was in 2018", not "orders that were a first order" | Logic |
| x23 first-order GMV, repeaters vs not | Grouped by the GMV value itself | Logic |

The pattern on both sets: once crashes are gone, the remaining errors are **grain and fan-out
mistakes** that produce plausible-looking numbers. That is exactly why answers here always show
their SQL, and why a human should read it before quoting a number.

## Run it yourself

```bash
# 1. Build the warehouse (separate repo)
git clone https://github.com/Kayv26/olist-analytics && cd olist-analytics
pip install -r requirements.txt && python download_data.py && python run_pipeline.py && cd ..

# 2. This repo
git clone https://github.com/Kayv26/analytics-copilot && cd analytics-copilot
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b                   # ~4.7 GB, free
python -m pytest -q                            # 32 tests
python evals/check_gold.py                     # validate the benchmark itself
python evals/run_eval.py --provider ollama     # full ablation (~25 min on an RTX 4060)
python evals/run_eval.py --provider ollama --questions heldout.yaml --tag heldout
streamlit run app.py
```

Set `OLIST_DB` if the warehouse isn't in a sibling `olist-analytics/` folder. For Claude, set
`ANTHROPIC_API_KEY`, `pip install anthropic`, and use `--provider claude`.

## Limitations

- **One model.** All numbers are for Qwen2.5-Coder 7B at temperature 0. A frontier model would
  score higher; the Claude backend is wired in but was not benchmarked (it costs money).
- **Small held-out set.** With 24 questions the 95% CIs are about ±17 points, wide enough that
  stage-by-stage differences on held-out are not significant.
- **The benchmark was written by one person** who also built the agent. The held-out set and
  the leakage tests limit, but cannot remove, that bias.
- **The scorer is strict about result shape.** At least one held-out "failure" (x10) is a
  correct answer in a different layout.

## Project structure

```
copilot/   agent.py (pipeline + configs) · guard.py · executor.py · compare.py · llm.py
           semantic.yaml · semantic_v2_rules.yaml (experimental) · examples.yaml
evals/     questions.yaml (dev) · heldout.yaml · check_gold.py · run_eval.py · make_figures.py
results/   per-question runs (jsonl), summary.json and REPORT.md for each set
tests/     32 tests: guard, comparator, leakage, self-repair, result check, read-only + thread-safe executor
app.py     Streamlit demo        mcp_server.py   MCP server
```
