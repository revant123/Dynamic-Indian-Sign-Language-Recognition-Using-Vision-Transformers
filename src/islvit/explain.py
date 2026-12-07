"""Explainability figures: where in each frame, and which frames, the model uses.

* Spatial: attention rollout (Abnar & Zuidema, 2020) through every DeiT block,
  read from the CLS token to the 14x14 patch grid, overlaid on each frame.
* Temporal: the temporal head's last-layer CLS-to-frame attention.

    python -m islvit.explain --frame-ckpt runs/deit_s/best.pt \
        --temporal-ckpt runs/deit_s/temporal_tf/best.pt \
        --manifest data/include50.csv --frames-dir .../frames16 --out runs/deit_s/explain --n 6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data.datasets import ClipDataset, build_transform
from .models.video import VideoClassifier
from .utils import IMAGENET_MEAN, IMAGENET_STD


class AttentionRecorder:
    """Capture softmaxed attention maps from every timm ViT block."""

    def __init__(self, vit) -> None:
        self.maps: list[torch.Tensor] = []
        self.handles = []
        for blk in vit.blocks:
            blk.attn.fused_attn = False  # the fused kernel never materialises the attention matrix
            self.handles.append(blk.attn.attn_drop.register_forward_hook(
                lambda m, inp, out: self.maps.append(inp[0].detach())))

    def clear(self) -> None:
        self.maps = []

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def rollout(maps: list[torch.Tensor], n_prefix: int = 1) -> torch.Tensor:
    """(B, H, N, N) per layer -> (B, grid*grid) CLS relevance over patches."""
    result = None
    for a in maps:
        a = a.mean(1)
        a = a + torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        result = a if result is None else a @ result
    cls_to_patches = result[:, 0, n_prefix:]
    return cls_to_patches / cls_to_patches.amax(-1, keepdim=True)


def denorm(x: torch.Tensor) -> np.ndarray:
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def explain_clip(model: VideoClassifier, clip: torch.Tensor, rec: AttentionRecorder):
    rec.clear()
    logits, t_attn = model(clip.unsqueeze(0), return_attn=True)
    n_prefix = getattr(model.backbone, "num_prefix_tokens", 1)
    rel = rollout(rec.maps, n_prefix)  # (T, P)
    g = int(round(rel.shape[-1] ** 0.5))
    heat = F.interpolate(rel.view(-1, 1, g, g), size=clip.shape[-2:], mode="bilinear",
                         align_corners=False)[:, 0]
    return logits[0].softmax(-1), heat.numpy(), None if t_attn is None else t_attn[0].numpy()


def figure(clip, heat, t_attn, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = clip.shape[0]
    cols = min(8, t)
    rows = int(np.ceil(t / cols))
    fig = plt.figure(figsize=(cols * 1.6, rows * 1.6 + 1.2))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1] * rows + [0.6])
    for i in range(t):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        ax.imshow(denorm(clip[i]))
        ax.imshow(heat[i], cmap="jet", alpha=0.45)
        ax.set_title(f"f{i}", fontsize=7)
        ax.axis("off")
    if t_attn is not None:
        ax = fig.add_subplot(gs[rows, :])
        ax.bar(range(t), t_attn, color="#1f4e8c")
        ax.set_xticks(range(t))
        ax.set_ylabel("temporal\nattention", fontsize=7)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-ckpt", required=True)
    ap.add_argument("--temporal-ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6, help="examples each of correct and wrong predictions")
    a = ap.parse_args(argv)

    model, meta = VideoClassifier.from_checkpoints(a.frame_ckpt, a.temporal_ckpt)
    if not hasattr(model.backbone, "blocks"):
        raise SystemExit("attention rollout needs a ViT/DeiT backbone")
    rec = AttentionRecorder(model.backbone)
    classes = meta["classes"]
    df = pd.read_csv(a.manifest)
    ds = ClipDataset(df, a.frames_dir, [a.split], 16, meta["n_frames"], build_transform(False))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    done = {"correct": 0, "wrong": 0}
    for k in range(len(ds)):
        if min(done.values()) >= a.n:
            break
        clip, y, vid = ds[k]
        prob, heat, t_attn = explain_clip(model, clip, rec)
        p = int(prob.argmax())
        kind = "correct" if p == y else "wrong"
        if done[kind] >= a.n:
            continue
        done[kind] += 1
        name = lambda i: classes[i].split("/")[-1]
        title = f"{vid}: true '{name(y)}', predicted '{name(p)}' ({prob[p]:.2f})"
        figure(clip, heat, t_attn, title, out / f"{kind}_{vid}.png")
    rec.remove()
    print(f"[explain] wrote {sum(done.values())} figures to {out}")


if __name__ == "__main__":
    main()
