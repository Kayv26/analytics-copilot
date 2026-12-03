"""README figure: accuracy of each pipeline stage on the dev set and the held-out set."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["raw", "semantic", "fewshot", "full"]
LABELS = ["Schema only", "+ Semantic layer", "+ Few-shot examples", "+ Self-repair"]
SETS = [("ollama_qwen2.5-coder-7b", "Dev set (80 questions)", "#257de0"),
        ("ollama_qwen2.5-coder-7b_heldout", "Held-out set (24 questions)", "#f47230")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main():
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    w = 0.36
    for k, (folder, label, color) in enumerate(SETS):
        s = json.loads((ROOT / "results" / folder / "summary.json").read_text(encoding="utf-8"))["configs"]
        acc = [s[c]["accuracy"] * 100 for c in STAGES]
        lo = [a - s[c]["ci95"][0] * 100 for a, c in zip(acc, STAGES)]
        hi = [s[c]["ci95"][1] * 100 - a for a, c in zip(acc, STAGES)]
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(len(STAGES))]
        ax.bar(xs, acc, w, color=color, label=label, zorder=2)
        ax.errorbar(xs, acc, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        for x, a in zip(xs, acc):
            ax.text(x, 3, f"{a:.1f}%", ha="center", va="bottom", fontsize=9, color="white", fontweight="bold", zorder=4)
    ax.set_xticks(range(len(STAGES)), LABELS, fontsize=9.5, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Execution accuracy (%)", color=INK2, fontsize=9.5)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(colors=INK2, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    ax.set_title("Each stage of the pipeline, Qwen2.5-Coder 7B running locally (whiskers: 95% bootstrap CI)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    out = ROOT / "docs" / "ablation.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
