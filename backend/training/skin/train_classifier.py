"""Fine-tune one backbone for skin-condition classification or ordinal acne-severity grading.

    python -m training.skin.train_classifier --task conditions --backbone tinyvit_21m --data DIR --weights DIR --out DIR

Recipe
* early stages frozen, AdamW with a lower backbone rate, cosine schedule with warm-up, weight EMA
* square-root class-balanced sampling, mixup and crop/colour/rotation augmentation
* conditions: cross-entropy with label smoothing
* acne: label-distribution learning over neighbouring grades (Wu et al., ICCV 2019) plus a squared
  earth-mover term, so a two-grade error costs more than a one-grade error
* the checkpoint is chosen on validation macro-F1; the test split is never read here
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from .backbones import SPECS, build, freeze, head_parameters
from .taxonomy import ACNE_LEVELS, CLASS_IDS

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def norm_stats(backbone: str):
    return ([0.5] * 3, [0.5] * 3) if backbone == "efficientnetv2_s" else (MEAN, STD)


class ArraySet(Dataset):
    def __init__(self, data: Path, task: str, split: str, tf, classes):
        with open(data / f"{task}.csv", newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.images = np.load(data / f"{task}.npy", mmap_mode="r")
        self.y = np.array([classes.index(r["label"]) for r in self.rows])
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a = np.array(self.images[int(self.rows[i]["index"])])
        return self.tf(torch.from_numpy(a).permute(2, 0, 1)), int(self.y[i])


def transforms(size: int, backbone: str, train: bool, task: str):
    mean, std = norm_stats(backbone)
    if train:
        scale = (0.35, 1.0) if task == "conditions" else (0.65, 1.0)
        aug = [v2.RandomResizedCrop(size, scale=scale, ratio=(0.8, 1.25), antialias=True), v2.RandomHorizontalFlip(),
               v2.RandomApply([v2.RandomRotation(20)], 0.4), v2.ColorJitter(0.25, 0.25, 0.15, 0.02),
               v2.RandomApply([v2.GaussianBlur(5, (0.1, 1.5))], 0.15)]
        if task == "conditions":
            aug.append(v2.RandomVerticalFlip(0.15))
        tail = [v2.RandomErasing(0.2, scale=(0.02, 0.12))]
    else:
        aug, tail = [v2.Resize((size, size), antialias=True)], []
    return v2.Compose(aug + [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)] + tail)


def soft_targets(y: torch.Tensor, n: int, task: str, smoothing: float = 0.1, sigma: float = 0.55) -> torch.Tensor:
    if task == "acne":
        d = torch.arange(n)[None].float() - y[:, None].float()
        t = torch.exp(-d ** 2 / (2 * sigma ** 2))
        return t / t.sum(1, keepdim=True)
    return F.one_hot(y, n).float() * (1 - smoothing) + smoothing / n


def criterion(logits, target, task):
    loss = -(target * F.log_softmax(logits, 1)).sum(1).mean()
    if task == "acne":
        cdf = logits.softmax(1).cumsum(1) - target.cumsum(1)
        loss = loss + 2.0 * (cdf ** 2).sum(1).mean()
    return loss


@torch.inference_mode()
def predict(model, loader, flip=True):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda" if x.is_cuda else "cpu", torch.bfloat16):
            z = model(x).float()
            if flip:
                z = (z + model(x.flip(3)).float()) / 2
        out.append(z.cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["conditions", "acne"], required=True)
    ap.add_argument("--backbone", choices=list(SPECS), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=2e-3)
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)

    classes = CLASS_IDS if a.task == "conditions" else ACNE_LEVELS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = ArraySet(a.data, a.task, "train", transforms(a.size, a.backbone, True, a.task), classes)
    val = ArraySet(a.data, a.task, "val", transforms(a.size, a.backbone, False, a.task), classes)
    counts = np.bincount(train.y, minlength=len(classes))
    sampler = WeightedRandomSampler((1 / np.sqrt(counts))[train.y], len(train), replacement=True)
    tl = DataLoader(train, a.batch, sampler=sampler, num_workers=a.workers, drop_last=True)
    vl = DataLoader(val, 64, num_workers=a.workers)

    model = build(a.backbone, len(classes), a.weights).to(device, memory_format=torch.channels_last)
    frozen = freeze(model, a.backbone)
    head = {id(p) for p in head_parameters(model)}
    groups = [dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in head], max_lr=a.lr),
              dict(params=[p for p in model.parameters() if id(p) in head], max_lr=a.head_lr)]
    opt = torch.optim.AdamW([dict(params=g["params"], lr=g["max_lr"]) for g in groups], weight_decay=0.05)
    steps = a.epochs * len(tl)
    warm = max(1, len(tl) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    ema = copy.deepcopy(model).eval()
    beta = torch.distributions.Beta(a.mixup, a.mixup) if a.mixup > 0 else None

    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.task}_{a.backbone}"
    best, history, step, t0 = -1.0, [], 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        for m in frozen:
            m.eval()  # keep frozen batch-norm statistics fixed
        total = 0.0
        for x, y in tl:
            x, t = x.to(device, memory_format=torch.channels_last), soft_targets(y, len(classes), a.task).to(device)
            if beta is not None and random.random() < 0.5:
                lam, perm = float(beta.sample()), torch.randperm(len(x))
                x, t = lam * x + (1 - lam) * x[perm], lam * t + (1 - lam) * t[perm]
            with torch.autocast(device, torch.bfloat16):
                logits = model(x)
            loss = criterion(logits.float(), t, a.task)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(0.99, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.mul_(decay).add_(p, alpha=1 - decay) if e.is_floating_point() else e.copy_(p)
            total += loss.item()
            if step % 20 == 0:
                print(f"  {name} epoch {epoch} step {step}/{steps} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
        z, y = predict(ema, vl, flip=False)
        pred = z.argmax(1).numpy()
        rec = dict(epoch=epoch, train_loss=round(total / len(tl), 4),
                   val_loss=round(F.cross_entropy(z, torch.from_numpy(y)).item(), 4),
                   val_accuracy=round(accuracy_score(y, pred), 4), val_macro_f1=round(f1_score(y, pred, average="macro"), 4),
                   minutes=round((time.time() - t0) / 60, 1))
        history.append(rec)
        print(name, rec, flush=True)
        if rec["val_macro_f1"] > best:
            best = rec["val_macro_f1"]
            half = {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}
            torch.save(dict(state_dict=half, backbone=a.backbone, task=a.task, classes=classes, size=a.size, epoch=epoch), a.out / f"{name}.pt")
        (a.out / f"{name}_history.json").write_text(json.dumps(dict(config={k: str(v) for k, v in vars(a).items() if k not in ("data", "weights", "out")},
                                                                    train_counts=dict(zip(classes, counts.tolist())), history=history), indent=2))
    print(name, "best val macro-F1", best)


if __name__ == "__main__":
    main()
