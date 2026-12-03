"""Unit tests: safety guard, result comparison, SQL extraction, the agent's repair loop,
and benchmark hygiene (few-shot examples must not leak evaluation questions)."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from copilot import guard  # noqa: E402
from copilot.agent import CONFIGS, AnalyticsAgent, ExampleRetriever, extract_sql, render_schema, load_semantic  # noqa: E402
from copilot.compare import results_match  # noqa: E402
from copilot.executor import Executor  # noqa: E402
from copilot.llm import ScriptedProvider  # noqa: E402

DB = ROOT.parent / "olist-analytics" / "olist.duckdb"
needs_db = pytest.mark.skipif(not DB.exists(), reason="warehouse not built")


# ------------------------------------------------------------------ guard
@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM fct_orders",
    "with t as (select * from fct_orders) select count(*) from t",
    "SELECT a.order_id FROM fct_orders a JOIN order_items b ON a.order_id=b.order_id LIMIT 5;",
    "SELECT 1 UNION ALL SELECT 2",
])
def test_guard_allows_reads(sql):
    assert guard.check(sql).sql


@pytest.mark.parametrize("sql,reason", [
    ("DROP TABLE fct_orders", "only SELECT"),
    ("DELETE FROM fct_orders", "only SELECT"),
    ("SELECT 1; DROP TABLE fct_orders", "exactly one statement"),
    ("SELECT * FROM read_csv('C:/secrets.csv')", "not allowed"),
    ("SELECT * FROM customers", "allow-list"),
    ("SELECT * FROM main.fct_orders", "schema-qualified"),
    ("COPY fct_orders TO 'x.csv'", "SELECT|allowed|parse"),
    ("ATTACH 'other.db'", "SELECT|allowed|parse"),
    ("", "empty"),
])
def test_guard_blocks(sql, reason):
    with pytest.raises(guard.GuardError, match=reason):
        guard.check(sql)


def test_guard_ignores_cte_names():
    assert guard.check("with customers as (select 1 x) select * from customers").tables == []


# ------------------------------------------------------------------ comparison
def test_match_ignores_column_order_and_names_and_extra_columns():
    gold = [("SP", 10.0), ("RJ", 5.0)]
    pred = [(5, "RJ", "extra"), (10, "SP", "extra")]
    assert results_match(pred, gold)


def test_match_float_tolerance_and_types():
    assert results_match([(0.93226,)], [(0.9322690992,)])
    assert results_match([(dt.date(2017, 1, 1), 3)], [(dt.datetime(2017, 1, 1), 3.0)])
    assert not results_match([(0.95,)], [(0.93,)])


def test_match_respects_order_when_asked():
    gold = [("a", 3), ("b", 2), ("c", 1)]
    shuffled = [("b", 2), ("a", 3), ("c", 1)]
    assert results_match(shuffled, gold, ordered=False)
    assert not results_match(shuffled, gold, ordered=True)


def test_match_row_count_and_missing_column():
    assert not results_match([(1,), (2,)], [(1,)])
    assert not results_match([("SP",)], [("SP", 10)])
    assert results_match([], [])


def test_match_does_not_cross_wire_columns():
    gold = [("a", 1, 2), ("b", 2, 1)]
    pred = [("a", 2, 1), ("b", 1, 2)]   # columns swapped consistently -> still the same table
    assert results_match(pred, gold)
    bad = [("a", 1, 1), ("b", 2, 2)]    # same per-column values but rows recombined wrongly
    assert not results_match(bad, gold)


# ------------------------------------------------------------------ prompt pieces
def test_extract_sql_variants():
    assert extract_sql("Here:\n```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("```\nselect 2\n```") == "select 2"
    assert extract_sql("Sure! SELECT 3 FROM t") == "SELECT 3 FROM t"


def test_schema_rendering_toggles_semantics():
    sem = load_semantic()
    raw = render_schema(sem, with_semantics=False)
    rich = render_schema(sem, with_semantics=True)
    assert "Business rules" not in raw and "is_valid_purchase" in raw
    assert "Business rules" in rich and len(rich) > 3 * len(raw)


def test_few_shot_examples_do_not_leak_eval_questions():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    ex = [e["question"] for e in yaml.safe_load((ROOT / "copilot" / "examples.yaml").read_text(encoding="utf-8"))]
    ev = [q["question"] for f in ("questions.yaml", "heldout.yaml")
          for q in yaml.safe_load((ROOT / "evals" / f).read_text(encoding="utf-8"))]
    assert not set(map(str.lower, ex)) & set(map(str.lower, ev))
    vec = TfidfVectorizer().fit(ex + ev)
    sims = cosine_similarity(vec.transform(ev), vec.transform(ex))
    assert sims.max() < 0.9, f"near-duplicate example (max cosine {sims.max():.2f})"


# ------------------------------------------------------------------ agent loop
@needs_db
def test_agent_self_repairs_after_error():
    bad = "```sql\nSELECT COUNT(*) FROM orders_table\n```"          # not in allow-list
    good = "```sql\nSELECT COUNT(*) FROM fct_orders WHERE is_valid_purchase\n```"
    llm = ScriptedProvider([bad, good])
    agent = AnalyticsAgent(llm, Executor(), CONFIGS["full"], ExampleRetriever())
    run = agent.ask("How many valid orders are there?")
    assert run.ok and len(run.attempts) == 2
    assert run.result.rows[0][0] == 98199
    # the second call must contain the error message as feedback
    assert "allow-list" in llm.calls[1]["messages"][-1]["content"]


@needs_db
def test_agent_without_repair_stops_after_first_error():
    llm = ScriptedProvider(["```sql\nSELEC broken\n```"])
    agent = AnalyticsAgent(llm, Executor(), CONFIGS["fewshot"], ExampleRetriever())
    run = agent.ask("anything")
    assert not run.ok and len(run.attempts) == 1 and run.error


@needs_db
def test_executor_is_read_only():
    ex = Executor()
    with pytest.raises(Exception):
        ex.run("CREATE TABLE x AS SELECT 1")


# ------------------------------------------------------------------ v2
def test_v2_rules_are_additive_and_only_in_v2_configs():
    from copilot.agent import load_semantic
    base, v2 = load_semantic(), load_semantic(rules_v2=True)
    assert v2["business_rules"][: len(base["business_rules"])] == base["business_rules"]
    assert len(v2["business_rules"]) > len(base["business_rules"])
    assert not CONFIGS["full"].rules_v2 and CONFIGS["v2"].rules_v2 and CONFIGS["v2"].result_check


def test_heldout_set_is_disjoint_from_dev_set():
    dev = {q["question"].lower() for q in yaml.safe_load((ROOT / "evals" / "questions.yaml").read_text(encoding="utf-8"))}
    held = {q["question"].lower() for q in yaml.safe_load((ROOT / "evals" / "heldout.yaml").read_text(encoding="utf-8"))}
    assert not dev & held


@needs_db
def test_result_check_keeps_query_when_model_says_ok():
    q = "```sql\nSELECT COUNT(*) FROM fct_orders WHERE is_valid_purchase\n```"
    llm = ScriptedProvider([q, "OK"])
    run = AnalyticsAgent(llm, Executor(), CONFIGS["v2"], ExampleRetriever()).ask("How many valid orders?")
    assert run.ok and not run.revised_by_check and run.result.rows[0][0] == 98199
    assert "returned 1 row" in llm.calls[1]["messages"][-1]["content"]


@needs_db
def test_result_check_adopts_a_runnable_revision():
    first = "```sql\nSELECT COUNT(*) FROM fct_orders\n```"
    fixed = "```sql\nSELECT COUNT(*) FROM fct_orders WHERE is_valid_purchase\n```"
    run = AnalyticsAgent(ScriptedProvider([first, fixed]), Executor(), CONFIGS["v2"], ExampleRetriever()).ask("valid orders?")
    assert run.revised_by_check and run.result.rows[0][0] == 98199


@needs_db
def test_result_check_ignores_a_broken_revision():
    first = "```sql\nSELECT COUNT(*) FROM fct_orders WHERE is_valid_purchase\n```"
    run = AnalyticsAgent(ScriptedProvider([first, "```sql\nSELEC nope\n```"]), Executor(), CONFIGS["v2"],
                         ExampleRetriever()).ask("valid orders?")
    assert run.ok and not run.revised_by_check and run.result.rows[0][0] == 98199


@needs_db
def test_executor_is_safe_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    ex = Executor()
    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(lambda _: ex.run("SELECT COUNT(*) FROM fct_orders").rows[0][0], range(24)))
    assert len(set(counts)) == 1


@needs_db
def test_cursor_keeps_external_access_disabled():
    ex = Executor()
    with pytest.raises(Exception):
        ex.run("SELECT * FROM read_csv('README.md')")
