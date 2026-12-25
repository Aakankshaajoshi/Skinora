"""Draw the confusion matrices, training curves and model comparison used by the app and the report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .taxonomy import CONDITIONS

INK, MUTED, SAGE, CLAY = "#1f2f23", "#5d6a5c", "#38503e", "#b06a3c"
RAMP = LinearSegmentedColormap.from_list("sage", ["#f6f7f2", "#b9c9b8", "#6f8f76", "#2b4032"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#cbd1c3", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def confusion(res, path):
    cm = np.array(res["confusion_matrix"])
    names = [CONDITIONS[c][0] if c in CONDITIONS else c.replace("_", " ").capitalize() for c in res["classes"]]
    big = len(names) > 6
    fig, ax = plt.subplots(figsize=(10.5, 9.5) if big else (5.6, 5.2))
    share = cm / cm.sum(1, keepdims=True).clip(1)
    ax.imshow(share, cmap=RAMP, vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if share[i, j] > 0.5 else INK, fontsize=9 if big else 12)
    ax.set_xticks(range(len(names)), names, rotation=45 if big else 0, ha="right" if big else "center")
    ax.set_yticks(range(len(names)), [f"{n} ({t})" for n, t in zip(names, cm.sum(1))])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (test photos)")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(runs, task, path):
    hist = {b: json.loads((runs / f"{task}_{b}_history.json").read_text())["history"] for b in ("resnet50", "efficientnetv2_s", "tinyvit_21m") if (runs / f"{task}_{b}_history.json").exists()}
    title = {"resnet50": "ResNet50", "efficientnetv2_s": "EfficientNetV2-S", "tinyvit_21m": "TinyViT-21M"}
    fig, axes = plt.subplots(1, len(hist), figsize=(3.9 * len(hist), 3.2), sharey=True)
    for ax, (b, h) in zip(np.atleast_1d(axes), hist.items()):
        e = [r["epoch"] for r in h]
        ax.plot(e, [r["val_accuracy"] for r in h], color=SAGE, lw=2, label="Accuracy")
        ax.plot(e, [r["val_macro_f1"] for r in h], color=CLAY, lw=2, ls="--", label="Macro F1")
        ax.set_title(title[b], fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e4e7de", lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
    np.atleast_1d(axes)[0].set_ylabel("Validation score")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def compare(res, path):
    rows = [*res["models"].items(), ("Ensemble", res["ensemble"])][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for i, (n, m) in enumerate(rows):
        lo, hi = m["accuracy_ci95"]
        c = CLAY if n == "Ensemble" else SAGE
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(m["accuracy"], i, "o", color=c, ms=9)
        ax.text(hi + 0.012, i, f"{m['accuracy']:.1%}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(right=ax.get_xlim()[1] + 0.04)
    ax.grid(axis="x", color="#e4e7de", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Test accuracy, with 95% interval")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for task in ("conditions", "acne"):
        res = json.loads((a.runs / f"{task}_results.json").read_text())
        confusion(res, a.out / f"{task}_confusion.png")
        curves(a.runs, task, a.out / f"{task}_curves.png")
        compare(res, a.out / f"{task}_models.png")
