"""Train the pose stream on extracted keypoints.

    python -m islvit.train_pose --manifest data/include50.csv \
        --keypoints runs/keypoints16.npz --out runs/pose_tf

Saves best.pt (chosen on validation videos), results.json, and val/test
logits so the pose stream can be fused with the ViT stream (islvit.fuse).
Trains in a few minutes on a T4; also fine on CPU.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import metrics
from .models.pose import FEAT_DIM, PoseClassifier, augment, augment_robust, features, prefix, trim
from .utils import get_device, save_checkpoint, save_json, seed_everything


class KeypointDataset(Dataset):
    def __init__(self, kps: np.ndarray, y: np.ndarray, train: bool, seed: int = 0, robust: bool = False) -> None:
        self.kps, self.y, self.train = kps, y, train
        self.augment = augment_robust if robust else augment
        self.rng = np.random.default_rng(seed)
        self.cache = None if train else [features(k) for k in kps]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        f = features(self.augment(self.kps[i], self.rng)) if self.train else self.cache[i]
        return torch.from_numpy(f), int(self.y[i])


def load_split(manifest: str, keypoints: str) -> dict:
    df = pd.read_csv(manifest)
    z = np.load(keypoints)
    pos = {v: i for i, v in enumerate(z["video_ids"])}
    missing = [v for v in df.video_id if v not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} manifest videos have no keypoints, e.g. {missing[:3]}")
    kps = z["kps"].astype(np.float32)
    out = {}
    for split in ("train", "val", "test"):
        d = df[df.split == split]
        if len(d):
            out[split] = (kps[[pos[v] for v in d.video_id]], d.label_idx.to_numpy(), d.video_id.tolist())
    out["classes"] = df.sort_values("label_idx").drop_duplicates("label_idx")["class_key"].tolist()
    return out


@torch.no_grad()
def predict(model, ds: KeypointDataset, device, bs: int = 256) -> np.ndarray:
    model.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False)
    return torch.cat([model(x.to(device)).float().cpu() for x, _ in loader]).numpy()


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--robust", action="store_true", help="also train on unfinished, mirrored and turned signs")
    ap.add_argument("--trim", action="store_true", help="cut the pauses before and after each sign")
    ap.add_argument("--outside", help="manifest of videos from other sources (columns: video_id, label_idx, split, source)")
    ap.add_argument("--outside-keypoints")
    ap.add_argument("--mix", type=float, default=0.15, help="share of outside clips in training; 0 = only test on them")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    device = get_device()
    data = load_split(a.manifest, a.keypoints)
    if a.trim:
        for s in ("train", "val", "test"):
            if s in data:
                data[s] = (np.stack([trim(k) for k in data[s][0]]), *data[s][1:])
    classes = data["classes"]
    n_cls = len(classes)
    tr_k, tr_y = data["train"][:2]
    sampler, outside = None, None
    if a.outside:
        outside = pd.read_csv(a.outside)
        z = np.load(a.outside_keypoints)
        pos = {v: i for i, v in enumerate(z["video_ids"])}
        out_k, out_y = z["kps"][[pos[v] for v in outside.video_id]].astype(np.float32), outside.label_idx.to_numpy()
        if a.trim:
            out_k = np.stack([trim(k) for k in out_k])
        use = (outside.split == "train").to_numpy()
        if a.mix > 0 and use.any():
            w = np.r_[np.full(len(tr_y), (1 - a.mix) / len(tr_y)), np.full(use.sum(), a.mix / use.sum())]
            sampler = WeightedRandomSampler(w, num_samples=len(tr_y))
            tr_k, tr_y = np.concatenate([tr_k, out_k[use]]), np.concatenate([tr_y, out_y[use]])
    tr = KeypointDataset(tr_k, tr_y, train=True, seed=a.seed, robust=a.robust)
    val_key = "val" if "val" in data else "test"
    va = KeypointDataset(*data[val_key][:2], train=False)
    te = KeypointDataset(*data["test"][:2], train=False)
    t = data["train"][0].shape[1]
    print(f"[pose] {n_cls} classes | videos train {len(tr)} val {len(va)} test {len(te)} | {t} frames | {device}")

    model = PoseClassifier(n_cls, dim=a.dim, depth=a.depth, dropout=a.dropout, max_len=max(32, t)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loader = DataLoader(tr, batch_size=a.bs, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                        drop_last=len(tr) > a.bs, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * max(1, len(loader)),
                                                pct_start=0.05)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(a), "num_classes": n_cls, "classes": classes, "frames": t, "feat_dim": FEAT_DIM}

    o_val = None
    if sampler is not None and (outside.split == "val").any():
        m = (outside.split == "val").to_numpy()
        o_val = KeypointDataset(out_k[m], out_y[m], train=False)
    best, bad, history = -1.0, 0, []
    for epoch in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        val = metrics.summary(predict(model, va, device), va.y, n_cls)
        history.append({"epoch": epoch, "loss": tot / max(n, 1), "val": val})
        score = val["top1"]
        if o_val is not None:      # choose the epoch that is good on both kinds of video
            val["outside_top1"] = metrics.summary(predict(model, o_val, device), o_val.y, n_cls)["top1"]
            score = (score + val["outside_top1"]) / 2
        if score > best:
            best, bad = score, 0
            save_checkpoint({**meta, "model": model.state_dict(), "epoch": epoch, "val": val}, out / "best.pt")
        else:
            bad += 1
        if epoch % 20 == 0 or bad == 0:
            print(f"[pose] ep {epoch:03d} loss {tot / max(n, 1):.3f} val top1 {val['top1']:.3f}", flush=True)
        if bad >= a.patience:
            break

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    val_logits = predict(model, va, device)
    test_logits = predict(model, te, device)
    test = metrics.summary(test_logits, te.y, n_cls)
    result = {"head": "pose_transformer", "frames": t, "head_params": n_params, "best_epoch": ck["epoch"],
              "val": ck["val"], "test": test,
              "confused_pairs": metrics.confused_pairs(test_logits, te.y, classes), "history": history}
    # Accuracy when only the first part of the sign has been seen
    result["test_early"] = {f"{int(f * 100)}%": metrics.summary(predict(model, KeypointDataset(
        np.stack([prefix(k, f) for k in te.kps]), te.y, train=False), device), te.y, n_cls)["top1"]
        for f in (0.25, 0.5, 0.75, 1.0)}
    if outside is not None:
        result["outside_test"] = {}
        for src, g in outside[outside.split == "test"].groupby("source"):
            s = metrics.summary(predict(model, KeypointDataset(out_k[g.index], out_y[g.index], train=False), device),
                                out_y[g.index], n_cls)
            result["outside_test"][src] = {"n": len(g), "top1": s["top1"], "top5": s["top5"]}
    print("[pose] early", result["test_early"], "| outside", result.get("outside_test"))
    save_json(result, out / "results.json")
    save_json(metrics.per_class(test_logits, te.y, classes), out / "per_class.json")
    np.savez_compressed(out / "val_logits.npz", logits=val_logits, y=va.y, video_ids=np.array(data[val_key][2]))
    np.savez_compressed(out / "test_logits.npz", logits=test_logits, y=te.y, video_ids=np.array(data["test"][2]))
    metrics.plot_confusion(test_logits, te.y, classes, str(out / "confusion.png"))
    print(f"[pose] TEST top1 {test['top1']:.4f} top5 {test['top5']:.4f} macro-F1 {test['macro_f1']:.4f} "
          f"(best val ep {ck['epoch']}, {n_params / 1e6:.2f}M params)")
    return result


if __name__ == "__main__":
    main()
