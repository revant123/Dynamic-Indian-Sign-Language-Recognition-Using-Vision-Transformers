"""Run the fine-tuned (frozen) backbone over every video and cache (T, D) embeddings.

The temporal head then trains on these cached features in minutes, without
touching images again. ``--aug-views K`` also stores K augmented passes over
the *training* videos: the backbone has already fitted the clean training
frames, so their clean features are easier than test features, and augmented
views narrow that gap for the temporal head.

    python -m islvit.extract_features --ckpt runs/deit_s/best.pt \
        --manifest data/include50.csv --frames-dir .../frames16 --out runs/deit_s/features.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.datasets import ClipDataset, build_transform
from .models.backbones import build_frame_model, embed
from .utils import get_device


@torch.no_grad()
def run(model, ds: ClipDataset, device, bs: int, workers: int) -> tuple[torch.Tensor, list, list]:
    amp = device.type == "cuda"
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    feats, ys, vids = [], [], []
    for clip, y, v in loader:
        b, t = clip.shape[:2]
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            f = embed(model, clip.flatten(0, 1).to(device, non_blocking=True))
        feats.append(f.float().view(b, t, -1).cpu().half())
        ys += y.tolist()
        vids += list(v)
    return torch.cat(feats), ys, vids


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stored-frames", type=int, default=16)
    ap.add_argument("--aug-views", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8, help="videos per batch (x16 frames)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    device = get_device()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_frame_model(ck["args"]["model"], ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    size = ck["args"].get("size", 224)

    df = pd.read_csv(a.manifest)
    out = {"classes": ck["classes"], "backbone": ck["args"]["model"], "dim": ck["dim"],
           "frame_ckpt": a.ckpt}
    for split in ("train", "val", "test"):
        ds = ClipDataset(df, a.frames_dir, [split], a.stored_frames, a.stored_frames, build_transform(False, size))
        if len(ds) == 0:
            continue
        f, y, v = run(model, ds, device, a.bs, a.workers)
        out[split] = {"feats": f, "y": torch.tensor(y), "video_ids": v}
        print(f"[features] {split}: {tuple(f.shape)}")
    if a.aug_views and "train" in out:
        views = []
        ds = ClipDataset(df, a.frames_dir, ["train"], a.stored_frames, a.stored_frames, build_transform(True, size))
        for k in range(a.aug_views):
            torch.manual_seed(1000 + k)
            f, y, v = run(model, ds, device, a.bs, a.workers)
            assert v == out["train"]["video_ids"]
            views.append(f)
        out["train"]["aug_feats"] = torch.stack(views)  # (K, N, T, D)
        print(f"[features] train augmented views: {tuple(out['train']['aug_feats'].shape)}")
    torch.save(out, a.out)
    print(f"[features] saved {a.out}")


if __name__ == "__main__":
    main()
