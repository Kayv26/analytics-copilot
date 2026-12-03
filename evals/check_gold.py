"""Validate the benchmark itself: every gold query must pass the guard, run, return rows,
and (for top-N questions) have no tie at the cut-off that would make the answer ambiguous."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot import guard  # noqa: E402
from copilot.executor import Executor  # noqa: E402

QUESTIONS = Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else "questions.yaml")


def main() -> int:
    qs = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    ex = Executor()
    problems = 0
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for q in qs:
        try:
            g = guard.check(q["sql"])
            res = ex.run(g.sql)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {q['id']}: {e}")
            problems += 1
            continue
        if not res.rows:
            print(f"EMPTY {q['id']}")
            problems += 1
        # tie check at LIMIT boundaries: re-run with LIMIT n+1 and compare the sort key
        m = re.search(r"LIMIT\s+(\d+)\s*$", q["sql"].strip(), re.I)
        if m:
            n = int(m.group(1))
            wider = ex.run(re.sub(r"LIMIT\s+\d+\s*$", f"LIMIT {n + 1}", q["sql"].strip(), flags=re.I))
            if len(wider.rows) > n and len(wider.rows[0]) > 1 and wider.rows[n - 1][-1] == wider.rows[n][-1]:
                print(f"TIE  {q['id']}: rows {n} and {n + 1} share the sort value {wider.rows[n][-1]}")
                problems += 1
        print(f"ok   {q['id']:4} {q['tier']:6} rows={len(res.rows):3}  first={res.rows[0] if res.rows else None}")
    tiers = {t: sum(q['tier'] == t for q in qs) for t in ('easy', 'medium', 'hard')}
    print(f"\n{len(qs)} questions {tiers}; problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
