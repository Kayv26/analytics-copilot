"""Benchmark the agent: execution accuracy per configuration (ablation), with bootstrap CIs,
paired McNemar tests between configurations, latency/token cost, and a failure taxonomy.

Usage:
  python evals/run_eval.py                       # local Ollama, all four configs
  python evals/run_eval.py --provider claude     # Claude Opus 5.5 (needs ANTHROPIC_API_KEY)
  python evals/run_eval.py --configs full --limit 10
Runs are appended to results/<run>/runs.jsonl and resumed if interrupted.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from copilot import guard  # noqa: E402
from copilot.agent import CONFIGS, AnalyticsAgent, ExampleRetriever  # noqa: E402
from copilot.compare import results_match  # noqa: E402
from copilot.executor import Executor  # noqa: E402
from copilot.llm import make_provider  # noqa: E402

ORDER = ["raw", "semantic", "fewshot", "full", "rules_v2", "v2"]


# ---------------------------------------------------------------- scoring
def classify(q: dict, run_rec: dict, pred_rows, gold_rows, correct: bool) -> str:
    if correct:
        return "correct"
    err = run_rec.get("error") or ""
    if err.startswith("GuardError"):
        return "guard_blocked"
    if err.startswith("TimeoutError"):
        return "timeout"
    if err:
        return "sql_error"
    pred_sql = (run_rec.get("sql") or "").lower()
    gold_sql = q["sql"].lower()
    if "is_valid_purchase" in gold_sql and "is_valid_purchase" not in pred_sql:
        return "business_rule_missed"
    if "is_delivered" in gold_sql and "is_delivered" not in pred_sql and "delivered_at" not in pred_sql:
        return "business_rule_missed"
    if q.get("ordered") and results_match(pred_rows, gold_rows, ordered=False):
        return "wrong_order"
    if len(pred_rows) != len(gold_rows):
        return "wrong_row_count"
    return "wrong_values"


def bootstrap_ci(xs: list[int], n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def mcnemar_exact(a: list[int], b: list[int]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes (b10 = a right/b wrong)."""
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b10 + b01
    if n == 0:
        return b10, b01, 1.0
    k = min(b10, b01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b10, b01, min(1.0, 2 * p)


# ---------------------------------------------------------------- run
def run(args) -> Path:
    qs = yaml.safe_load((ROOT / "evals" / args.questions).read_text(encoding="utf-8"))
    if args.limit:
        qs = qs[: args.limit]
    provider_kw = {"model": args.model} if args.model else {}
    provider = make_provider(args.provider, **provider_kw)
    model_name = getattr(provider, "model", args.provider)
    out = ROOT / "results" / (f"{provider.name}_{model_name.replace(':', '-').replace('/', '-')}"
                              + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["config"], r["id"]))

    ex = Executor()
    gold = {q["id"]: ex.run(guard.check(q["sql"]).sql).rows for q in qs}
    retriever = ExampleRetriever()
    with runs_path.open("a", encoding="utf-8") as f:
        for cname in args.configs:
            agent = AnalyticsAgent(provider, ex, CONFIGS[cname], retriever)
            for i, q in enumerate(qs, 1):
                if (cname, q["id"]) in done:
                    continue
                r = agent.ask(q["question"])
                pred_rows = r.result.rows if r.ok else []
                correct = r.ok and results_match(pred_rows, gold[q["id"]], ordered=bool(q.get("ordered")))
                rec = {
                    "config": cname, "id": q["id"], "tier": q["tier"], "correct": int(correct),
                    "sql": r.sql, "error": r.error, "attempts": len(r.attempts),
                    "repaired": int(correct and any(a.error for a in r.attempts)),
                    "revised_by_check": int(r.revised_by_check),
                    "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                    "seconds": round(r.seconds, 2),
                }
                rec["category"] = classify(q, rec, pred_rows, gold[q["id"]], correct)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{cname:8}] {i:2}/{len(qs)} {q['id']:4} {'OK ' if correct else 'XX '} "
                      f"{rec['category']:20} {rec['seconds']:6.1f}s", flush=True)
    summarize(out, qs, model_name)
    return out


# ---------------------------------------------------------------- report
def summarize(out: Path, qs: list[dict], model_name: str) -> dict:
    recs = [json.loads(l) for l in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    q_ids = [q["id"] for q in qs]
    by_cfg: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in recs:
        by_cfg[r["config"]][r["id"]] = r
    cfgs = [c for c in ORDER if c in by_cfg and all(i in by_cfg[c] for i in q_ids)]

    summary = {"model": model_name, "n_questions": len(q_ids), "configs": {}, "tests": []}
    for c in cfgs:
        rows = [by_cfg[c][i] for i in q_ids]
        xs = [r["correct"] for r in rows]
        lo, hi = bootstrap_ci(xs)
        tiers = {}
        for t in ("easy", "medium", "hard"):
            tx = [r["correct"] for r in rows if r["tier"] == t]
            tiers[t] = {"n": len(tx), "accuracy": sum(tx) / len(tx) if tx else None}
        secs = sorted(r["seconds"] for r in rows)
        summary["configs"][c] = {
            "accuracy": sum(xs) / len(xs), "ci95": [lo, hi], "by_tier": tiers,
            "repaired": sum(r["repaired"] for r in rows),
            "median_seconds": secs[len(secs) // 2],
            "avg_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
            "failures": dict(Counter(r["category"] for r in rows if not r["correct"]).most_common()),
        }
    for a, b in zip(cfgs, cfgs[1:]):
        xa = [by_cfg[a][i]["correct"] for i in q_ids]
        xb = [by_cfg[b][i]["correct"] for i in q_ids]
        b10, b01, p = mcnemar_exact(xa, xb)
        summary["tests"].append({"from": a, "to": b, "fixed": b01, "broke": b10, "p_value": p})
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out, summary)
    make_charts(out, summary)
    return summary


def write_report(out: Path, s: dict) -> None:
    lines = [f"# Benchmark results: {s['model']} ({s['n_questions']} questions)\n",
             "| Config | Execution accuracy | 95% CI | Easy | Medium | Hard | Self-repairs | Median s/question |",
             "|---|---|---|---|---|---|---|---|"]
    for c, v in s["configs"].items():
        t = v["by_tier"]
        lines.append(
            f"| {c} | **{v['accuracy']:.1%}** | {v['ci95'][0]:.1%}–{v['ci95'][1]:.1%} | "
            f"{t['easy']['accuracy']:.0%} | {t['medium']['accuracy']:.0%} | {t['hard']['accuracy']:.0%} | "
            f"{v['repaired']} | {v['median_seconds']:.1f} |")
    lines += ["", "## Paired comparisons (exact McNemar test)", "",
              "| Step | Questions fixed | Questions broken | p-value |", "|---|---|---|---|"]
    for t in s["tests"]:
        lines.append(f"| {t['from']} → {t['to']} | {t['fixed']} | {t['broke']} | {t['p_value']:.3g} |")
    if s["configs"]:
        last = list(s["configs"])[-1]
        lines += ["", f"## Failure taxonomy ({last})", "", "| Category | Questions |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s["configs"][last]["failures"].items()]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_charts(out: Path, s: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = list(s["configs"])
    if not cfgs:
        return
    acc = [s["configs"][c]["accuracy"] * 100 for c in cfgs]
    lo = [acc[i] - s["configs"][c]["ci95"][0] * 100 for i, c in enumerate(cfgs)]
    hi = [s["configs"][c]["ci95"][1] * 100 - acc[i] for i, c in enumerate(cfgs)]
    labels = {"raw": "Raw schema", "semantic": "+ Semantic layer", "fewshot": "+ Few-shot", "full": "+ Self-repair",
              "rules_v2": "+ v2 rules", "v2": "+ Result check"}
    fig, ax = plt.subplots(figsize=(1.6 * len(cfgs) + 1.5, 4))
    bars = ax.bar([labels.get(c, c) for c in cfgs], acc, yerr=[lo, hi], capsize=5, color="#2f5d8a")
    for b, a in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, a + 3, f"{a:.0f}%", ha="center", fontsize=10)
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Ablation: what each component adds ({s['model']}, n={s['n_questions']}, 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)

    tiers = ["easy", "medium", "hard"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.8 / len(cfgs)
    for k, c in enumerate(cfgs):
        vals = [(s["configs"][c]["by_tier"][t]["accuracy"] or 0) * 100 for t in tiers]
        ax.bar([i + k * w for i in range(3)], vals, w, label=labels.get(c, c))
    ax.set_xticks([i + w * (len(cfgs) - 1) / 2 for i in range(3)], [t.title() for t in tiers])
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Accuracy by question difficulty")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "by_tier.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--configs", nargs="+", default=ORDER, choices=ORDER)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--questions", default="questions.yaml", help="benchmark file in evals/ (e.g. heldout.yaml)")
    p.add_argument("--tag", default="", help="suffix for the results folder, e.g. v1_heldout")
    args = p.parse_args()
    out = run(args)
    print(f"\nWrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
