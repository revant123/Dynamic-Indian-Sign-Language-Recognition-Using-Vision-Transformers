"""Late fusion of the ViT (appearance) and pose (skeleton) streams.

    python -m islvit.fuse --a runs/deit_s/temporal_tf --b runs/pose_tf --out runs/fusion

Each stream's logits become log-probabilities and are mixed as
    w * log p_a + (1 - w) * log p_b.
w is chosen on the *validation* videos only (grid 0..1 in steps of 0.05,
ties broken towards 0.5); the test set is scored once with that w. The
result also reports w = 0.5 so the gain is not just tuning.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import metrics
from .utils import save_json


def _logp(x: np.ndarray) -> np.ndarray:
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def _load(run: Path, split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    z = np.load(run / f"{split}_logits.npz")
    return _logp(z["logits"]), z["y"], [str(v) for v in z["video_ids"]]


def _align(a, b):
    la, ya, va = a
    lb, yb, vb = b
    pos = {v: i for i, v in enumerate(vb)}
    common = [i for i, v in enumerate(va) if v in pos]
    if len(common) < len(va):
        print(f"[fuse] warning: only {len(common)}/{len(va)} videos present in both streams")
    j = [pos[va[i]] for i in common]
    assert (ya[common] == yb[j]).all(), "label mismatch between streams"
    return la[common], lb[j], ya[common], [va[i] for i in common]


def fuse(run_a: str, run_b: str, out: str, step: float = 0.05) -> dict:
    ra, rb = Path(run_a), Path(run_b)
    va_a, va_b, va_y, _ = _align(_load(ra, "val"), _load(rb, "val"))
    te_a, te_b, te_y, te_v = _align(_load(ra, "test"), _load(rb, "test"))
    n_cls = te_a.shape[1]

    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    scores = [(metrics.topk_acc(w * va_a + (1 - w) * va_b, va_y), -abs(w - 0.5), w) for w in grid]
    best_w = max(scores)[2]
    res = {
        "head": "fusion", "frames": None, "stream_a": str(ra), "stream_b": str(rb), "weight_a": float(best_w),
        "val": metrics.summary(best_w * va_a + (1 - best_w) * va_b, va_y, n_cls),
        "test": metrics.summary(best_w * te_a + (1 - best_w) * te_b, te_y, n_cls),
        "test_equal_weight": metrics.summary(0.5 * te_a + 0.5 * te_b, te_y, n_cls),
        "test_stream_a": metrics.summary(te_a, te_y, n_cls),
        "test_stream_b": metrics.summary(te_b, te_y, n_cls),
        "val_curve": [{"w": float(w), "val_top1": float(s)} for s, _, w in scores],
    }
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    save_json(res, o / "results.json")
    fused = best_w * te_a + (1 - best_w) * te_b
    np.savez_compressed(o / "test_logits.npz", logits=fused, y=te_y, video_ids=np.array(te_v))
    print(f"[fuse] w_a={best_w:.2f} (val) | TEST top1: a {res['test_stream_a']['top1']:.4f}, "
          f"b {res['test_stream_b']['top1']:.4f}, fused {res['test']['top1']:.4f} "
          f"(equal weights {res['test_equal_weight']['top1']:.4f})")
    return res


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="run dir with val_logits.npz/test_logits.npz (e.g. ViT temporal)")
    ap.add_argument("--b", required=True, help="second run dir (e.g. pose stream)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return fuse(a.a, a.b, a.out)


if __name__ == "__main__":
    main()
