"""MCP server: exposes the warehouse and the copilot as tools to any MCP client
(Claude Desktop, Claude Code, IDE agents).

Run:  python mcp_server.py           (stdio transport)
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer  # MCP Python SDK v2 (FastMCP was renamed MCPServer)
from mcp.server.mcpserver.exceptions import ToolError

from copilot import guard
from copilot.agent import AnalyticsAgent, load_semantic, narrate
from copilot.executor import Executor
from copilot.llm import make_provider

mcp = MCPServer("olist-analytics-copilot")
_sem = load_semantic()
_ex = Executor()


@mcp.tool()
def list_tables() -> dict:
    """List the analytics tables with their grain and description."""
    return {t: f"{s['grain']}. {s['description']}" for t, s in _sem["tables"].items()}


@mcp.tool()
def describe_table(table: str) -> dict:
    """Column-level documentation for one table, plus the warehouse's business rules."""
    if table not in _sem["tables"]:
        raise ValueError(f"unknown table {table!r}; call list_tables first")
    return {"columns": _sem["tables"][table]["columns"], "business_rules": _sem["business_rules"]}


@mcp.tool()
def run_sql(sql: str, max_rows: int = 100) -> dict:
    """Run ONE read-only SELECT against the warehouse. Writes, file access and
    non-allow-listed tables are rejected by an AST-level guard."""
    try:
        checked = guard.check(sql)
        res = _ex.run(checked.sql)
    except guard.GuardError as e:
        raise ToolError(f"Query rejected by safety guard: {e}") from e
    except Exception as e:  # noqa: BLE001 - surface DB errors so the calling agent can fix its SQL
        raise ToolError(f"Query failed: {str(e).splitlines()[0]}") from e
    return {"columns": res.columns, "rows": [list(map(str, r)) for r in res.rows[:max_rows]],
            "row_count": len(res.rows), "truncated": res.truncated or len(res.rows) > max_rows}


@mcp.tool()
def ask(question: str) -> dict:
    """Answer a business question end to end: the copilot writes SQL, validates and runs it,
    self-repairs on errors, and summarises the result in plain English."""
    provider = make_provider()
    run = AnalyticsAgent(provider, _ex).ask(question)
    return {"answer": narrate(provider, run), "sql": run.sql, "attempts": len(run.attempts),
            "columns": run.result.columns if run.ok else [],
            "rows": [list(map(str, r)) for r in run.result.rows[:50]] if run.ok else []}


if __name__ == "__main__":
    mcp.run()
