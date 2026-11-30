"""Figures:  python -m lorasql.viz"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import ROOT

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def results(include=None, out="results.png"):
    """Bars per method; runs that differ only in seed (suffix _s1, _s2) are pooled into mean + min-max error bars."""
    import re

    R = json.loads((ROOT / "docs" / "results.json").read_text())
    groups: dict[str, list[str]] = {}
    for k in R:
        g = re.sub(r"_s\d+$", "", k)
        if include is None or g in include:
            groups.setdefault(g, []).append(k)
    labels = list(groups) if include is None else [g for g in include if g in groups]
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(labels)), 4.8))
    x = np.arange(len(labels))
    for off, split, col, name in ((-0.2, "test_iid", "#2a9d8f", "seen templates, new wording + values"),
                                  (0.2, "test_ood", "#e76f51", "held-out query shapes")):
        vals = [[100 * R[k][split]["exec_acc"] for k in groups[g]] for g in labels]
        mean = np.array([np.mean(v) for v in vals])
        err = np.array([[m - min(v), max(v) - m] for m, v in zip(mean, vals)]).T
        bars = ax.bar(x + off, mean, 0.4, color=col, label=name)
        multi = [i for i, v in enumerate(vals) if len(v) > 1]
        if multi:
            ax.errorbar(x[multi] + off, mean[multi], yerr=err[:, multi], fmt="none", ecolor="#333", capsize=3, lw=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5 + (max(v) - np.mean(v)), f"{b.get_height():.0f}",
                    ha="center", fontsize=8.5)
    ax.set_xticks(x, [g.replace(":", "\n").replace("SmolLM2-", "") + (f"\n({len(groups[g])} seeds)" if len(groups[g]) > 1 else "")
                      for g in labels], fontsize=8.5)
    ax.set(ylabel="execution accuracy (%)", ylim=(0, 105))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Text-to-SQL on a real SQLite DB: prompting vs fine-tuning", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / out, dpi=110, facecolor="white")
    plt.close(fig)


def loss_curves():
    files = [f for f in sorted((ROOT / "docs").glob("train_*.json")) if "_s" not in f.stem.split("train_")[1]]
    if not files:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for f in files:
        d = json.loads(f.read_text())
        y = np.convolve(d["loss"], np.ones(5) / 5, mode="valid")
        ax.plot(y, label=f'{d["name"]} ({d["trainable"] / 1e6:.2f}M params, {d["seconds"] / 60:.0f} min)')
    ax.set(xlabel="step (batch 8)", ylabel="train loss (SQL tokens)", yscale="log")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Training curves on CPU", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "loss.png", dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    results()
    loss_curves()
