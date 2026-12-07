"""Stage 1: fine-tune a frame backbone (DeiT-Small by default) on single frames.

Every frame inherits its video's label. Model selection uses the held-out
*validation videos*; the test videos are touched once, at the very end.

    python -m islvit.train_frame --manifest data/include50.csv \
        --frames-dir /content/drive/MyDrive/islvit/frames16 \
        --out runs/deit_s --model deit_small_patch16_224

Re-running the same command resumes from ``<out>/last.pt`` (Colab-safe).

``--split random_frame`` trains the deliberately leaky baseline for the
leakage experiment (frames of every video are shuffled into train and test).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import metrics
from .data.datasets import FrameDataset, build_transform, random_frame_split, video_overlap
from .models.backbones import build_frame_model, freeze_blocks, param_groups
from .utils import AverageMeter, get_device, save_checkpoint, save_json, seed_everything


def cosine_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def evaluate_items(model, ds: FrameDataset, bs: int, workers: int, device, amp: bool) -> dict:
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    logits, y = predict(model, loader, device, amp)
    res = {"frame": metrics.summary(logits, y)}
    vl, vy, _ = metrics.video_level(logits, y, [v for v, _, _ in ds.items])
    res["video_meanpool"] = metrics.summary(vl, vy)
    return res, logits, y


def build_sets(a, df: pd.DataFrame):
    tr_tf, ev_tf = build_transform(True, a.size), build_transform(False, a.size)
    if a.split == "random_frame":
        tr_items, te_items = random_frame_split(df, a.stored_frames, 0.2, a.seed)
        print(f"[frame] LEAKY random-frame split: {video_overlap(tr_items, te_items):.1%} of test frames "
              f"come from videos also seen in training")
        train = FrameDataset(tr_items, a.frames_dir, tr_tf)
        val = FrameDataset(te_items, a.frames_dir, ev_tf)
        test = val
    else:
        mk = lambda s, tf: FrameDataset.from_manifest(df, a.frames_dir, s, a.stored_frames, a.frames, tf)
        train, val, test = mk(["train"], tr_tf), mk(["val"], ev_tf), mk(["test"], ev_tf)
    return train, val, test


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deit_small_patch16_224")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--split", choices=["video", "random_frame"], default="video")
    ap.add_argument("--stored-frames", type=int, default=16)
    ap.add_argument("--frames", type=int, default=16, help="frames per video used for training")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--freeze-blocks", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5, help="early stop after N epochs without val gain")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    device = get_device()
    amp = device.type == "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.manifest)
    classes = df.sort_values("label_idx").drop_duplicates("label_idx")["class_key"].tolist()
    n_cls = len(classes)
    train, val, test = build_sets(a, df)
    print(f"[frame] {a.model} | {n_cls} classes | frames train {len(train)} val {len(val)} test {len(test)} | {device}")

    model = build_frame_model(a.model, n_cls, pretrained=not a.no_pretrained, drop_path=a.drop_path)
    freeze_blocks(model, a.freeze_blocks)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.head_lr_mult, a.wd))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    loader = DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                        pin_memory=True, drop_last=len(train) > a.bs)
    steps_per_epoch = a.max_steps or len(loader)
    total = steps_per_epoch * a.epochs
    base_lrs = [g["lr"] for g in opt.param_groups]

    start_epoch, best, history, bad = 0, -1.0, [], 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history, bad = ck["epoch"] + 1, ck["best"], ck["history"], ck.get("bad", 0)
        print(f"[frame] resumed from epoch {start_epoch}")

    meta = {"args": vars(a), "num_classes": n_cls, "classes": classes, "dim": model.num_features}
    for epoch in range(start_epoch, a.epochs):
        model.train()
        t0, lm, am = time.time(), AverageMeter(), AverageMeter()
        for step, (x, y) in enumerate(loader):
            if a.max_steps and step >= a.max_steps:
                break
            g = epoch * steps_per_epoch + step
            f = cosine_warmup(g, total, int(a.warmup_epochs * steps_per_epoch))
            for pg, lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = lr * f
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            lm.update(loss.item(), len(y))
            am.update((logits.argmax(1) == y).float().mean().item(), len(y))

        res, _, _ = evaluate_items(model, val, a.bs * 2, a.workers, device, amp)
        score = res["video_meanpool"]["top1"]
        rec = {"epoch": epoch, "train_loss": lm.avg, "train_acc": am.avg, "val": res,
               "secs": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[frame] ep {epoch:02d} loss {lm.avg:.3f} train {am.avg:.3f} | val frame "
              f"{res['frame']['top1']:.3f} video {score:.3f} | {rec['secs']}s")
        if score > best:
            best, bad = score, 0
            save_checkpoint({**meta, "model": model.state_dict(), "epoch": epoch, "val": res}, out / "best.pt")
        else:
            bad += 1
        save_checkpoint({**meta, "model": model.state_dict(), "opt": opt.state_dict(),
                         "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
                         "history": history, "bad": bad}, out / "last.pt")
        if bad >= a.patience:
            print(f"[frame] early stop: no val gain for {a.patience} epochs")
            break

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    test_res, logits, y = evaluate_items(model, test, a.bs * 2, a.workers, device, amp)
    result = {"model": a.model, "params": n_params, "split": a.split, "best_epoch": ck["epoch"],
              "val": ck["val"], "test": test_res, "history": history}
    save_json(result, out / "results.json")
    np.savez_compressed(out / "test_frame_logits.npz", logits=logits, y=y,
                        video_ids=np.array([v for v, _, _ in test.items]))
    print(f"[frame] TEST frame top1 {test_res['frame']['top1']:.4f} | video (mean-pool) top1 "
          f"{test_res['video_meanpool']['top1']:.4f} top5 {test_res['video_meanpool']['top5']:.4f}")
    return result


if __name__ == "__main__":
    main()
