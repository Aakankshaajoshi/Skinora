"""Build leakage-aware manifests for the skin-condition and acne-severity classifiers.

Several DermNet photos can show the same patient, and web sets repeat images. Images are linked when they
are near-duplicates by perceptual hash or by deep-feature similarity. Each linked group is then
assigned to one split as a whole.

    python -m training.skin.prepare_data --dermnet DIR --web DIR --acne DIR --weights DIR --out DIR
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .backbones import load_pretrained
from .taxonomy import ACNE_LEVELS, CLASS_IDS, WEB_FOLDERS, label_from_filename

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
IMG = {".jpg", ".jpeg", ".png", ".webp"}


def load_square(path: Path, side: int) -> np.ndarray:
    """Shorter side to ``side``, longer side limited to 1.5x by a centre crop, stored letterbox-free."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    if max(w, h) > 1.5 * min(w, h):
        m = int(1.5 * min(w, h))
        im = ImageOps.fit(im, (m, h) if w > h else (w, m), centering=(0.5, 0.5))
    return np.asarray(ImageOps.fit(im, (side, side), Image.Resampling.BICUBIC))


def dhash(a: np.ndarray) -> int:
    g = np.asarray(Image.fromarray(a).convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=int)
    return int("".join("1" if x else "0" for x in (g[:, 1:] > g[:, :-1]).ravel()), 2)


@torch.inference_mode()
def embed(images: np.ndarray, weights: Path) -> np.ndarray:
    model = load_pretrained("tinyvit_21m", weights).eval()
    model.reset_classifier(0)
    out = []
    for i in range(0, len(images), 32):
        x = torch.from_numpy((images[i:i + 32] / 255.0 - MEAN) / STD).permute(0, 3, 1, 2).float()
        with torch.autocast("cpu", torch.bfloat16):
            out.append(model(x).float().numpy())
    f = np.concatenate(out)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def group(hashes: list[int], feats: np.ndarray, sim: float, bits: int) -> np.ndarray:
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    s = feats @ feats.T
    for i, j in zip(*np.where(np.triu(s, 1) > sim)):
        parent[find(i)] = find(j)
    h = np.array([[(x >> b) & 1 for b in range(64)] for x in hashes], dtype=np.int16)
    d = h @ (1 - h).T + (1 - h) @ h.T
    for i, j in zip(*np.where((np.triu(np.ones_like(d), 1) > 0) & (d <= bits))):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(hashes))])


def split_groups(labels: list[str], groups: np.ndarray, seed: int, fractions=(0.70, 0.15, 0.15)) -> list[str]:
    """Greedy stratified assignment of whole groups to splits, class by class, largest groups first."""
    rng = random.Random(seed)
    members = collections.defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    by_class = collections.defaultdict(list)
    for g, idx in members.items():
        by_class[collections.Counter(labels[i] for i in idx).most_common(1)[0][0]].append(g)
    out = [""] * len(labels)
    names = ("train", "val", "test")
    for cls in sorted(by_class):
        gs = by_class[cls]
        rng.shuffle(gs)
        total = sum(len(members[g]) for g in gs)
        count = dict.fromkeys(names, 0)
        for g in gs:
            size = len(members[g])
            pick = "train"
            if size <= 0.10 * total:  # a large cluster always stays in training
                room = {n: f * total - count[n] for n, f in zip(names[1:], fractions[1:])}
                best = max(room, key=room.get)
                if room[best] >= size / 2:
                    pick = best
            count[pick] += len(members[g])
            for i in members[g]:
                out[i] = pick
    return out


def write(rows, images, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}.npy", images)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "file", "source", "label", "group", "split"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dermnet", type=Path)
    ap.add_argument("--web", type=Path)
    ap.add_argument("--acne", type=Path, help="folder with stage_1..stage_4 (or mild..very_severe) sub-folders, at any depth")
    ap.add_argument("--acne-split", type=Path, help="clean_splits_manifest.json; files must be named acne04_<index>.jpg")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=260, help="maximum DermNet images per class")
    ap.add_argument("--web-cap", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    summary = {}

    if a.dermnet:
        items = collections.defaultdict(dict)
        for p in sorted(a.dermnet.rglob("*")):
            if p.suffix.lower() in IMG and (c := label_from_filename(p.name)):
                items[c].setdefault(p.name.lower(), p)  # DermNet repeats some files in two folders
        chosen = []
        for c in CLASS_IDS:
            ps = list(items[c].values())
            rng.shuffle(ps)
            chosen += [(p, "dermnet", c) for p in ps[:a.cap]]
        if a.web:
            for folder, c in WEB_FOLDERS.items():
                ps = sorted(p for p in a.web.rglob("*") if p.parent.name == folder and p.suffix.lower() in IMG)
                ps = [p for p in ps if min(Image.open(p).size) >= 150]
                rng.shuffle(ps)
                chosen += [(p, "web", c) for p in ps[:a.web_cap]]
        images = np.stack([load_square(p, 288) for p, _, _ in chosen])
        small = np.stack([np.asarray(Image.fromarray(x).resize((224, 224))) for x in images])
        feats, hashes = embed(small, a.weights), [dhash(x) for x in images]
        g = group(hashes, feats, sim=0.94, bits=4)
        labels = [c for _, _, c in chosen]
        # The same picture under two different labels is ambiguous and is dropped.
        keep, seen = [], {}
        s = feats @ feats.T
        np.fill_diagonal(s, 0)
        lab = np.array(labels)
        conflict = ((s > 0.965) & (lab[:, None] != lab[None, :])).any(1)
        for i in range(len(chosen)):
            if not conflict[i] and hashes[i] not in seen:
                seen[hashes[i]] = i
                keep.append(i)
        split = split_groups([labels[i] for i in keep], g[keep], a.seed)
        rows = [dict(index=n, file=chosen[i][0].name, source=chosen[i][1], label=labels[i], group=int(g[i]), split=split[n]) for n, i in enumerate(keep)]
        write(rows, images[keep], a.out, "conditions")
        tab = collections.Counter((r["label"], r["split"]) for r in rows)
        summary["conditions"] = {c: {s: tab[c, s] for s in ("train", "val", "test")} for c in CLASS_IDS}
        summary["conditions_info"] = dict(candidates=len(chosen), kept=len(keep), label_conflicts=int(conflict.sum()), groups=len(set(g[keep].tolist())))

    if a.acne:
        chosen = []
        for i, level in enumerate(ACNE_LEVELS):
            for p in sorted(a.acne.rglob("*")):
                if p.suffix.lower() in IMG and p.parent.name in (f"stage_{i + 1}", level):
                    chosen.append((p, "acne04", level))
        images = np.stack([load_square(p, 384) for p, _, _ in chosen])
        small = np.stack([np.asarray(Image.fromarray(x).resize((224, 224))) for x in images])
        feats, hashes = embed(small, a.weights), [dhash(x) for x in images]
        g = group(hashes, feats, sim=0.95, bits=4)
        labels = [c for _, _, c in chosen]
        split = split_groups(labels, g, a.seed)
        if a.acne_split:  # the team's fixed Term 1 split, for results comparable with E1 to E4
            fixed = {i: {"validation": "val"}.get(k, k) for k, idx in json.loads(a.acne_split.read_text())["splits"].items() for i in idx}
            split = [fixed[int(p.stem.split("_")[-1])] for p, _, _ in chosen]
        rows = [dict(index=i, file=p.name, source=s, label=c, group=int(g[i]), split=split[i]) for i, (p, s, c) in enumerate(chosen)]
        write(rows, images, a.out, "acne")
        tab = collections.Counter((r["label"], r["split"]) for r in rows)
        summary["acne"] = {c: {s: tab[c, s] for s in ("train", "val", "test")} for c in ACNE_LEVELS}
        summary["acne_info"] = dict(images=len(rows), groups=len(set(g.tolist())), largest_group=max(collections.Counter(g.tolist()).values()))

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
