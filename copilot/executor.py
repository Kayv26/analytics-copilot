"""Read-only DuckDB execution with a time limit and a row cap."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

# The warehouse is built by github.com/Kayv26/olist-analytics (python run_pipeline.py).
# Point OLIST_DB at its olist.duckdb, or clone both repos side by side.
DEFAULT_DB = Path(os.environ.get("OLIST_DB") or
                  Path(__file__).resolve().parents[2] / "olist-analytics" / "olist.duckdb")


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


class Executor:
    def __init__(self, db_path: str | Path = DEFAULT_DB, timeout_s: float = 20.0, max_rows: int = 10_000):
        self.db_path = str(db_path)
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self._con = duckdb.connect(self.db_path, read_only=True)
        # Belt and braces: DuckDB refuses file access even if the guard missed something.
        self._con.execute("SET enable_external_access = false")

    def run(self, sql: str) -> QueryResult:
        # One cursor per query: a DuckDB connection must not be shared across threads
        # (Streamlit sessions and MCP calls may run concurrently); cursors may.
        cur = self._con.cursor()
        timer = threading.Timer(self.timeout_s, cur.interrupt)
        start = time.perf_counter()
        timer.start()
        try:
            cur.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchmany(self.max_rows + 1)
        except duckdb.InterruptException as e:
            raise TimeoutError(f"query exceeded {self.timeout_s:.0f}s") from e
        finally:
            timer.cancel()
            cur.close()
        truncated = len(rows) > self.max_rows
        return QueryResult(cols, rows[: self.max_rows], truncated, time.perf_counter() - start)

    def close(self) -> None:
        self._con.close()
