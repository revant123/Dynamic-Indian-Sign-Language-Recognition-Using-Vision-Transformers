"""Stage 2: train a temporal head on cached frame embeddings.

    python -m islvit.train_temporal --features runs/deit_s/features.pt \
        --out runs/deit_s/temporal_tf --head transformer

``--head mean`` gives the order-blind baseline for the
"does temporal modelling help?" ablation; ``--frames 8`` the frame-count one.
Trains in minutes on a T4 (or even on CPU).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import metrics
from .data.datasets import pick_frames
from .models.temporal import build_head
from .utils import get_device, save_checkpoint, save_json, seed_everything


def temporal_augment(x: torch.Tensor, p_drop: float = 0.1, noise: float = 0.05) -> torch.Tensor:
    """Feature-space augmentation: replace random frames by a neighbour, add noise,
    and apply a small random speed change (resample the sequence)."""
    b, t, d = x.shape
    x = x.clone()
    if p_drop > 0:
        mask = torch.rand(b, t, device=x.device) < p_drop
        shifted = torch.roll(x, 1, dims=1)
        x[mask] = shifted[mask]
    speed = torch.empty(b).uniform_(0.85, 1.15)
    idx = []
    for s in speed.tolist():
        span = min(t - 1, (t - 1) * s)
        start = np.random.uniform(0, t - 1 - span)
        idx.append(torch.linspace(start, start + span, t).round().long())
    x = torch.stack([x[i, j] for i, j in enumerate(idx)])
    return x + noise * torch.randn_like(x) * x.std(dim=-1, keepdim=True)


@torch.no_grad()
def predict(head, feats: torch.Tensor, device, bs: int = 256) -> np.ndarray:
    head.eval()
    return torch.cat([head(feats[i:i + bs].float().to(device)).cpu()
                      for i in range(0, len(feats), bs)]).numpy()


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", choices=["transformer", "mean", "gru"], default="transformer")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    device = get_device()
    data = torch.load(a.features, map_location="cpu", weights_only=False)
    classes, dim = data["classes"], data["dim"]
    n_cls = len(classes)
    sel = torch.as_tensor(pick_frames(data["train"]["feats"].shape[1], a.frames))
    tr = data["train"]
    Xtr = tr["feats"][:, sel]
    Xtr_aug = tr["aug_feats"][:, :, sel] if ("aug_feats" in tr and not a.no_aug) else None
    ytr = tr["y"]
    val_key = "val" if "val" in data else "test"
    Xva, yva = data[val_key]["feats"][:, sel], data[val_key]["y"].numpy()
    Xte, yte = data["test"]["feats"][:, sel], data["test"]["y"].numpy()

    head = build_head(a.head, dim, n_cls, depth=a.depth, dropout=a.dropout, max_len=max(32, a.frames)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * max(1, len(Xtr) // a.bs + 1),
                                                pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(a), "num_classes": n_cls, "classes": classes, "dim": dim,
            "backbone": data["backbone"], "frame_ckpt": data.get("frame_ckpt")}

    best, bad, history = -1.0, 0, []
    for epoch in range(a.epochs):
        head.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            if Xtr_aug is not None:
                # Each sample: either its clean features or one random augmented view.
                v = torch.randint(0, Xtr_aug.shape[0] + 1, (len(j),))
                x = torch.stack([Xtr[jj] if vv == 0 else Xtr_aug[vv - 1, jj] for jj, vv in zip(j, v)])
            else:
                x = Xtr[j]
            x = x.float().to(device)
            if not a.no_aug:
                x = temporal_augment(x)
            loss = crit(head(x), ytr[j].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        val = metrics.summary(predict(head, Xva, device), yva, n_cls)
        history.append({"epoch": epoch, "loss": tot / len(Xtr), "val": val})
        if val["top1"] > best:
            best, bad = val["top1"], 0
            save_checkpoint({**meta, "model": head.state_dict(), "epoch": epoch, "val": val}, out / "best.pt")
        else:
            bad += 1
        if epoch % 10 == 0 or bad == 0:
            print(f"[temporal] ep {epoch:03d} loss {tot / len(Xtr):.3f} val top1 {val['top1']:.3f}")
        if bad >= a.patience:
            break

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    head.load_state_dict(ck["model"])
    logits = predict(head, Xte, device)
    test = metrics.summary(logits, yte, n_cls)
    n_params = sum(p.numel() for p in head.parameters())
    result = {"head": a.head, "frames": a.frames, "head_params": n_params, "best_epoch": ck["epoch"],
              "val": ck["val"], "test": test, "confused_pairs": metrics.confused_pairs(logits, yte, classes),
              "history": history}
    save_json(result, out / "results.json")
    save_json(metrics.per_class(logits, yte, classes), out / "per_class.json")
    np.savez_compressed(out / "test_logits.npz", logits=logits, y=yte, video_ids=np.array(data["test"]["video_ids"]))
    np.savez_compressed(out / "val_logits.npz", logits=predict(head, Xva, device), y=yva,
                        video_ids=np.array(data[val_key]["video_ids"]))
    metrics.plot_confusion(logits, yte, classes, str(out / "confusion.png"))
    print(f"[temporal] {a.head} ({a.frames} frames) TEST top1 {test['top1']:.4f} top5 {test['top5']:.4f} "
          f"macro-F1 {test['macro_f1']:.4f} (best val ep {ck['epoch']})")
    return result


if __name__ == "__main__":
    main()
