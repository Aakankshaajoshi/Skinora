"""Calibrate each model, build the ensemble on validation data and score everything once on the test split.

Writes ``<task>_ensemble.json`` (used by the app), ``<task>_results.json`` (all metrics) and the figures.

* temperature scaling (Guo et al., 2017) fitted on validation logits, one temperature per model
* ensemble weights searched on validation macro-F1, ties resolved by log loss
* abstention threshold: lowest confidence at which validation selective accuracy reaches the target
* 95% confidence intervals from 2,000 bootstrap resamples of linked image groups
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)
from torch.utils.data import DataLoader

from .backbones import CORE, SPECS, build
from .taxonomy import CONDITIONS, PRIORITY_CLASSES
from .train_classifier import ArraySet, predict, transforms


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.3), np.log(4), 120))
    zt, yt = torch.from_numpy(z), torch.from_numpy(y)
    return float(min(grid, key=lambda t: F.cross_entropy(zt / t, yt).item()))


def softmax(z, t=1.0):
    return F.softmax(torch.from_numpy(z) / t, 1).numpy()


def ece(p, y, bins=10):
    conf, ok, total = p.max(1), p.argmax(1) == y, 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(total)


def metrics(p, y, task, groups=None, classes=None, n_boot=2000):
    pred = p.argmax(1)
    k = p.shape[1]
    out = dict(n=len(y), accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro"), log_loss=log_loss(y, p, labels=range(k)), ece=ece(p, y),
               macro_auroc=roc_auc_score(y, p, multi_class="ovr", labels=range(k)))
    if task == "conditions":
        out["top3_accuracy"] = float(np.mean([t in np.argsort(-r)[:3] for r, t in zip(p, y)]))
        pri = [classes.index(c) for c in PRIORITY_CLASSES]
        t, s = np.isin(y, pri), p[:, pri].sum(1)
        out["priority_auroc"] = roc_auc_score(t, s)
    else:
        out["within_one_grade"] = float(np.mean(abs(pred - y) <= 1))
        out["quadratic_kappa"] = cohen_kappa_score(y, pred, weights="quadratic")
        out["mae"] = float(np.mean(abs(pred - y)))
    if groups is not None:
        rng = np.random.default_rng(0)
        ids = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in ids}
        acc, f1 = [], []
        for _ in range(n_boot):
            idx = np.concatenate([members[g] for g in rng.choice(ids, len(ids))])
            acc.append((pred[idx] == y[idx]).mean())
            f1.append(f1_score(y[idx], pred[idx], average="macro", labels=np.unique(y[idx])))
        out["accuracy_ci95"] = [float(x) for x in np.percentile(acc, [2.5, 97.5])]
        out["macro_f1_ci95"] = [float(x) for x in np.percentile(f1, [2.5, 97.5])]
    return {a: (round(b, 6) if isinstance(b, float) else [round(x, 6) for x in b] if isinstance(b, list) else b) for a, b in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["conditions", "acne"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--backbones", nargs="+", default=CORE)
    ap.add_argument("--reuse", action="store_true", help="reuse saved logits")
    ap.add_argument("--priority-sensitivity", type=float, default=0.95, help="validation sensitivity wanted for the referral flag")
    ap.add_argument("--target", type=float, default=0.90, help="validation accuracy wanted on accepted predictions")
    a = ap.parse_args()
    logits, cache = {}, a.runs / f"{a.task}_logits.npz"
    done = np.load(cache) if a.reuse and cache.exists() else None
    for b in a.backbones:
        ck = torch.load(a.runs / f"{a.task}_{b}.pt", map_location="cpu", weights_only=True)
        classes = ck["classes"]
        if done is not None and f"{b}_test" in done:
            rows = ArraySet(a.data, a.task, "test", None, classes).rows
            for split in ("val", "test"):
                logits[b, split] = done[f"{b}_{split}"]
            yv, yt = done["y_val"], done["y_test"]
            continue
        model = build(b, len(classes))
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
        for split in ("val", "test"):
            ds = ArraySet(a.data, a.task, split, transforms(ck["size"], b, False, a.task), classes)
            z, y = predict(model, DataLoader(ds, 64))
            logits[b, split] = z.numpy()
            if split == "val":
                yv = y
            else:
                yt, rows = y, ds.rows
        print("scored", b, flush=True)

    np.savez_compressed(cache, y_val=yv, y_test=yt, **{f"{b}_{s}": v for (b, s), v in logits.items()})
    temps = {b: fit_temperature(logits[b, "val"], yv) for b in a.backbones}
    pv = {b: softmax(logits[b, "val"], temps[b]) for b in a.backbones}
    pt = {b: softmax(logits[b, "test"], temps[b]) for b in a.backbones}
    best = None
    grid = np.arange(0, 1.01, 0.1)
    for w in itertools.product(grid, repeat=len(a.backbones)):
        if abs(sum(w) - 1) > 1e-6 or min(w) < 0.1:  # every model keeps a vote
            continue
        p = sum(wi * pv[b] for wi, b in zip(w, a.backbones))
        key = (round(f1_score(yv, p.argmax(1), average="macro"), 3), -log_loss(yv, p, labels=range(p.shape[1])))
        if best is None or key > best[0]:
            best = (key, w)
    weights = {b: round(float(w), 2) for b, w in zip(a.backbones, best[1])}
    ev, et = (sum(weights[b] * p[b] for b in a.backbones) for p in (pv, pt))
    te = fit_temperature(np.log(ev + 1e-9), yv)
    ev, et = softmax(np.log(ev + 1e-9), te), softmax(np.log(et + 1e-9), te)

    conf, ok = ev.max(1), ev.argmax(1) == yv
    threshold = next((round(float(t), 2) for t in np.arange(0.2, 0.95, 0.01) if (conf >= t).sum() >= 20 and ok[conf >= t].mean() >= a.target), 0.6)
    acc = et.max(1) >= threshold
    groups = np.array([int(r["group"]) for r in rows])
    src = np.array([r["source"] for r in rows])

    results = dict(task=a.task, classes=classes, test_counts=dict(zip(classes, np.bincount(yt, minlength=len(classes)).tolist())),
                   models={SPECS[b]["title"]: metrics(pt[b], yt, a.task, groups, classes) for b in a.backbones},
                   ensemble=metrics(et, yt, a.task, groups, classes),
                   validation={**{SPECS[b]["title"]: metrics(pv[b], yv, a.task, None, classes) for b in a.backbones}, "ensemble": metrics(ev, yv, a.task, None, classes)},
                   abstention=dict(threshold=threshold, test_coverage=round(float(acc.mean()), 4), test_accuracy_when_accepted=round(float((et.argmax(1) == yt)[acc].mean()), 4)),
                   per_class={c: {k: int(v) if k == "support" else round(float(v), 4) for k, v in m.items()} for c, m in classification_report(yt, et.argmax(1), labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0).items() if c in classes},
                   confusion_matrix=confusion_matrix(yt, et.argmax(1), labels=range(len(classes))).tolist(),
                   by_source={s: dict(n=int((src == s).sum()), accuracy=round(float((et.argmax(1) == yt)[src == s].mean()), 4)) for s in np.unique(src)})
    config = dict(task=a.task, classes=classes, backbones=a.backbones, temperatures={k: round(v, 3) for k, v in temps.items()}, weights=weights, ensemble_temperature=round(te, 3), threshold=threshold)
    if a.task == "conditions":
        # Priority flag: summed probability of the pre-cancer and cancer classes, tuned on validation for the wanted sensitivity.
        pri = [classes.index(c) for c in PRIORITY_CLASSES]
        tv, sv = np.isin(yv, pri), ev[:, pri].sum(1)
        cut = round(float(np.quantile(sv[tv], 1 - a.priority_sensitivity, method="lower")), 3)
        tt, st = np.isin(yt, pri), et[:, pri].sum(1) >= cut
        results["priority_flag"] = dict(cutoff=cut, sensitivity=round(float(st[tt].mean()), 4), specificity=round(float((~st[~tt]).mean()), 4), positives=int(tt.sum()), negatives=int((~tt).sum()))
        config.update(priority_cutoff=cut, display={k: v[0] for k, v in CONDITIONS.items()}, triage={k: v[1] for k, v in CONDITIONS.items()})
    (a.runs / f"{a.task}_ensemble.json").write_text(json.dumps(config, indent=2))
    (a.runs / f"{a.task}_results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(a.runs / f"{a.task}_test_probs.npz", y=yt, ensemble=et, **{b: pt[b] for b in a.backbones})
    with open(a.runs / f"{a.task}_test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "true", "predicted", "confidence"])
        for r, p in zip(rows, et):
            w.writerow([r["file"], r["source"], r["label"], classes[p.argmax()], round(float(p.max()), 4)])
    print(json.dumps({k: results[k] for k in ("models", "ensemble", "abstention", "by_source")}, indent=1))


if __name__ == "__main__":
    main()
