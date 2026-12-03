"""Execution-accuracy comparison between a predicted and a gold query result.

Rules (documented in the README):
- Column names and column order are ignored; extra predicted columns are allowed.
- Every gold column must be matched by a predicted column with the same multiset of values.
- Rows are then compared as a multiset, or in order when the question asks for an ordering.
- Floats are compared after rounding to 2 decimals (relative tolerance for large numbers).
"""
from __future__ import annotations

import datetime as dt
import decimal
import math
from collections import Counter


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int,)):
        return float(v)
    if isinstance(v, (float, decimal.Decimal)):
        f = float(v)
        if math.isnan(f):
            return None
        if abs(f) >= 1000:
            # keep 6 significant figures for large money totals
            return float(f"{f:.6g}")
        return round(f, 2)
    if isinstance(v, dt.datetime):
        return v.date().isoformat() if (v.hour, v.minute, v.second) == (0, 0, 0) else v.isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v).strip()


def _col(rows, j):
    return [norm(r[j]) for r in rows]


def results_match(pred_rows, gold_rows, ordered: bool = False) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    if not gold_rows:
        return True
    n_gold = len(gold_rows[0])
    n_pred = len(pred_rows[0]) if pred_rows else 0
    if n_pred < n_gold:
        return False

    gold_cols = [Counter(map(repr, _col(gold_rows, j))) for j in range(n_gold)]
    pred_cols = [Counter(map(repr, _col(pred_rows, j))) for j in range(n_pred)]
    candidates = [[k for k in range(n_pred) if pred_cols[k] == gold_cols[j]] for j in range(n_gold)]
    if any(not c for c in candidates):
        return False

    gold_proj = [tuple(norm(v) for v in r) for r in gold_rows]
    # Try each consistent assignment of gold columns to predicted columns (usually just one).
    for assign in _assignments(candidates):
        pred_proj = [tuple(norm(r[k]) for k in assign) for r in pred_rows]
        if ordered:
            if pred_proj == gold_proj:
                return True
        elif Counter(map(repr, pred_proj)) == Counter(map(repr, gold_proj)):
            return True
    return False


def _assignments(candidates, limit: int = 2000):
    out, count = [], 0

    def rec(j, used, acc):
        nonlocal count
        if count >= limit:
            return
        if j == len(candidates):
            out.append(tuple(acc))
            count += 1
            return
        for k in candidates[j]:
            if k not in used:
                rec(j + 1, used | {k}, acc + [k])

    rec(0, frozenset(), [])
    return out
