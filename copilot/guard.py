"""SQL safety guard: the agent may only run a single read-only SELECT over allow-listed tables.

Checks are done on the parsed syntax tree (sqlglot), not with regexes, so tricks like
comments, string literals or mixed case cannot smuggle a write through.
"""
from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {
    "fct_orders", "order_items", "stg_products", "sellers", "payments",
    "reviews", "int_customer_first_order",
}

# DuckDB table functions / statements that read files, change state or reach outside the database.
BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
    "read_blob", "glob", "parquet_scan", "csv_scan", "sniff_csv", "query_table", "query",
}

WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Merge,
    exp.Command, exp.Copy, exp.Attach, exp.Detach, exp.Set, exp.Pragma, exp.Use,
    exp.Transaction, exp.Commit, exp.Rollback, exp.LoadData,
)


class GuardError(ValueError):
    """Raised when SQL is not allowed to run."""


@dataclass
class GuardResult:
    sql: str            # normalised SQL that will run
    tables: list[str]   # base tables referenced


def check(sql: str, allowed_tables: set[str] = ALLOWED_TABLES) -> GuardResult:
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise GuardError("empty query")
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:  # pragma: no cover - message depends on sqlglot
        raise GuardError(f"could not parse SQL: {str(e).splitlines()[0]}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise GuardError(f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        raise GuardError(f"only SELECT queries are allowed, got {type(tree).__name__}")
    for node in tree.walk():
        if isinstance(node, WRITE_NODES):
            raise GuardError(f"statement type {type(node).__name__} is not allowed")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in BLOCKED_FUNCTIONS:
                raise GuardError(f"function {name}() is not allowed")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables: list[str] = []
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not name:
            # e.g. a table function such as read_csv('x') parsed as a table
            raise GuardError("table functions are not allowed")
        if name in cte_names:
            continue
        if t.args.get("db") or t.args.get("catalog"):
            raise GuardError(f"schema-qualified table {t.sql()} is not allowed")
        if name not in allowed_tables:
            raise GuardError(f"table {name} is not in the allow-list")
        tables.append(name)
    return GuardResult(sql=tree.sql(dialect="duckdb"), tables=sorted(set(tables)))
