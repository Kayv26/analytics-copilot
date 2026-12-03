"""The analytics agent: question -> context -> SQL -> guard -> execute -> (self-repair) -> result.

Every capability is a switch on AgentConfig, so the evaluation can measure what each one adds
(an ablation study) instead of assuming it helps.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import guard
from .executor import Executor, QueryResult
from .llm import Provider

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AgentConfig:
    name: str = "full"
    semantic_layer: bool = True   # table/column descriptions, business rules, join paths
    few_shot: int = 3             # retrieved worked examples (0 = off)
    repair_rounds: int = 2        # retries after a guard or execution error (0 = off)
    rules_v2: bool = False        # extra business rules from v1 error analysis (semantic_v2_rules.yaml)
    result_check: bool = False    # show the model its own result and let it correct a wrong query once


CONFIGS = {
    "raw": AgentConfig("raw", semantic_layer=False, few_shot=0, repair_rounds=0),
    "semantic": AgentConfig("semantic", semantic_layer=True, few_shot=0, repair_rounds=0),
    "fewshot": AgentConfig("fewshot", semantic_layer=True, few_shot=3, repair_rounds=0),
    "full": AgentConfig("full", semantic_layer=True, few_shot=3, repair_rounds=2),
    "rules_v2": AgentConfig("rules_v2", semantic_layer=True, few_shot=3, repair_rounds=2, rules_v2=True),
    "v2": AgentConfig("v2", semantic_layer=True, few_shot=3, repair_rounds=2, rules_v2=True, result_check=True),
}


@dataclass
class Attempt:
    sql: str
    error: str | None = None


@dataclass
class AgentRun:
    question: str
    config: str
    sql: str | None = None
    result: QueryResult | None = None
    error: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    revised_by_check: bool = False

    @property
    def ok(self) -> bool:
        return self.result is not None


def load_semantic(path: Path = HERE / "semantic.yaml", rules_v2: bool = False) -> dict:
    sem = yaml.safe_load(path.read_text(encoding="utf-8"))
    if rules_v2:
        extra = yaml.safe_load((HERE / "semantic_v2_rules.yaml").read_text(encoding="utf-8"))
        sem["business_rules"] = sem["business_rules"] + extra["business_rules"]
    return sem


def render_schema(sem: dict, with_semantics: bool) -> str:
    lines = []
    if with_semantics:
        lines.append(f"Warehouse: {sem['warehouse']}\n")
        lines.append("Business rules:")
        lines += [f"- {r}" for r in sem["business_rules"]]
        lines.append("")
    lines.append("Tables (DuckDB):")
    for t, spec in sem["tables"].items():
        if with_semantics:
            lines.append(f"\n{t}  -- {spec['grain']}. {spec['description']}")
            lines += [f"  {c}: {d}" for c, d in spec["columns"].items()]
        else:
            lines.append(f"{t}({', '.join(spec['columns'])})")
    if with_semantics:
        lines.append("\nJoin paths:")
        lines += [f"- {j}" for j in sem["joins"]]
    return "\n".join(lines)


class ExampleRetriever:
    """Dynamic few-shot: pick the k most similar solved examples by TF-IDF cosine similarity.
    The example library is disjoint from the evaluation questions (checked in tests)."""

    def __init__(self, path: Path = HERE / "examples.yaml"):
        self.examples = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([e["question"] for e in self.examples])

    def top(self, question: str, k: int) -> list[dict]:
        if k <= 0:
            return []
        sims = cosine_similarity(self.vec.transform([question]), self.matrix)[0]
        return [self.examples[i] for i in sims.argsort()[::-1][:k]]


SYSTEM_TEMPLATE = """You are a senior analytics engineer who writes DuckDB SQL to answer business questions.

{schema}

Instructions:
- Answer with ONE read-only SELECT query (CTEs are fine) inside a ```sql code block, and nothing else.
- Use only the tables and columns listed above.
- Return only the columns the question asks for, with readable aliases.
- Round money to 2 decimals and rates to 4 decimals only if the question asks for rounding.
- When the question asks for a top-N or a ranking, ORDER BY accordingly and LIMIT N."""

RESULT_CHECK = """The query ran and returned {n} row(s) with columns {cols}. First rows:
{rows}

Check this result against the question: correct filters, one row per requested group, the right
aggregation and the requested ordering / limit. If it answers the question exactly, reply with just OK.
Otherwise reply with a corrected query in a ```sql block only."""

SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    m = SQL_BLOCK.search(text)
    if m:
        return m.group(1).strip()
    m = re.search(r"\b(with|select)\b.*", text, re.S | re.I)
    return m.group(0).strip() if m else text.strip()


class AnalyticsAgent:
    def __init__(self, provider: Provider, executor: Executor | None = None,
                 config: AgentConfig = CONFIGS["full"], retriever: ExampleRetriever | None = None):
        self.provider = provider
        self.executor = executor or Executor()
        self.config = config
        self.sem = load_semantic(rules_v2=config.rules_v2)
        self.retriever = retriever or ExampleRetriever()
        self.system = SYSTEM_TEMPLATE.format(schema=render_schema(self.sem, config.semantic_layer))

    def build_messages(self, question: str) -> list[dict]:
        msgs: list[dict] = []
        for ex in self.retriever.top(question, self.config.few_shot):
            msgs.append({"role": "user", "content": ex["question"]})
            msgs.append({"role": "assistant", "content": f"```sql\n{ex['sql'].strip()}\n```"})
        msgs.append({"role": "user", "content": question})
        return msgs

    def ask(self, question: str) -> AgentRun:
        run = AgentRun(question=question, config=self.config.name)
        start = time.perf_counter()
        messages = self.build_messages(question)
        for round_no in range(self.config.repair_rounds + 1):
            reply = self.provider.complete(self.system, messages, max_tokens=800)
            run.input_tokens += reply.input_tokens
            run.output_tokens += reply.output_tokens
            sql = extract_sql(reply.text)
            attempt = Attempt(sql=sql)
            run.attempts.append(attempt)
            try:
                checked = guard.check(sql)
                run.result = self.executor.run(checked.sql)
                run.sql = checked.sql
                run.error = None
                break
            except (guard.GuardError, TimeoutError, Exception) as e:  # noqa: BLE001 - any DB error is feedback
                attempt.error = f"{type(e).__name__}: {str(e).splitlines()[0][:400]}"
                run.error = attempt.error
                run.sql = sql
                if round_no < self.config.repair_rounds:
                    messages = messages + [
                        {"role": "assistant", "content": reply.text},
                        {"role": "user", "content": (
                            f"That query failed with:\n{attempt.error}\n"
                            "Fix it. Reply with the corrected query in a ```sql block only.")},
                    ]
        if self.config.result_check and run.ok:
            self._check_result(run, messages, reply.text)
        run.seconds = time.perf_counter() - start
        return run

    def _check_result(self, run: AgentRun, messages: list[dict], last_reply: str) -> None:
        """One result-aware self-review. The revised query replaces the original only if it runs."""
        res = run.result
        preview = "\n".join(str(tuple(r)) for r in res.rows[:5]) or "(no rows)"
        msgs = messages + [{"role": "assistant", "content": last_reply},
                           {"role": "user", "content": RESULT_CHECK.format(n=len(res.rows), cols=res.columns, rows=preview)}]
        reply = self.provider.complete(self.system, msgs, max_tokens=800)
        run.input_tokens += reply.input_tokens
        run.output_tokens += reply.output_tokens
        if not SQL_BLOCK.search(reply.text):
            return  # model is satisfied with its result
        sql = extract_sql(reply.text)
        attempt = Attempt(sql=sql)
        run.attempts.append(attempt)
        try:
            checked = guard.check(sql)
            new = self.executor.run(checked.sql)
        except Exception as e:  # noqa: BLE001
            attempt.error = f"result-check revision rejected: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            return
        run.result, run.sql, run.revised_by_check = new, checked.sql, True


def _fmt(v) -> str:
    if v is None:
        return "NULL (missing)"
    if isinstance(v, float):
        return f"{v:,.4f}" if abs(v) < 1 else f"{v:,.2f}"
    return str(v)


def narrate(provider: Provider, run: AgentRun, max_rows: int = 30) -> str:
    """Turn a result table into a short plain-English answer (interactive use, not scored)."""
    if not run.ok:
        return f"I couldn't answer that: {run.error}"
    if not run.result.rows:
        return "The query ran but returned no rows."
    cols = run.result.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in run.result.rows[:max_rows]]
    if len(run.result.rows) > max_rows:
        lines.append(f"(... {len(run.result.rows) - max_rows} more rows)")
    reply = provider.complete(
        "You are a concise business analyst writing for a manager. Answer the question in 1-3 full "
        "sentences of plain English using only numbers from the result table; round sensibly and give "
        "units (BRL, %, days). Interpret column names (e.g. is_on_time = true means delivered on time). "
        "Do not repeat the table, do not use bullet points, do not invent numbers. If a row is "
        "NULL/missing, say briefly what it likely represents or ignore it.",
        [{"role": "user", "content": f"Question: {run.question}\n\nSQL result:\n" + "\n".join(lines)}],
        max_tokens=300,
    )
    return reply.text.strip()
