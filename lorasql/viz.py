"""Figures:  python -m lorasql.viz"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import ROOT

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def results():
    R = json.loads((ROOT / "docs" / "results.json").read_text())
    labels = list(R)
    iid = [100 * R[k]["test_iid"]["exec_acc"] for k in labels]
    ood = [100 * R[k]["test_ood"]["exec_acc"] for k in labels]
    fig, ax = plt.subplots(figsize=(max(8, 1.15 * len(labels)), 4.6))
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.2, iid, 0.4, color="#2a9d8f", label="seen templates, new wording + values")
    b2 = ax.bar(x + 0.2, ood, 0.4, color="#e76f51", label="held-out query shapes")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [k.replace(":", "\n").replace("SmolLM2-", "") for k in labels], fontsize=8.5)
    ax.set(ylabel="execution accuracy (%)", ylim=(0, 105))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Text-to-SQL on a real SQLite DB: prompting vs fine-tuning", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "results.png", dpi=110, facecolor="white")
    plt.close(fig)


def loss_curves():
    files = sorted((ROOT / "docs").glob("train_*.json"))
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
