"""Pose stream: per-frame body + hand features -> temporal transformer -> sign.

Features per frame (192 values), all computed from the (T, 75, 3) keypoints:

* body frame (106): 11 upper-body points + 42 hand points, centred on the
  mid-shoulder point and divided by shoulder width. This encodes *where*
  the hands are relative to the body (location and movement of a sign).
* hand shape (84): each hand's 21 points relative to its own wrist, divided
  by that hand's size. This encodes the *handshape*, independent of where
  the hand is or how far the signer stands from the camera.
* flags (2): per hand, 1 = detected, 0.5 = filled in from neighbouring
  frames, 0 = absent.

The same numpy functions are used in training and in the live app.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .temporal import TemporalTransformerHead

BODY_IDX = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16]   # nose, eyes, mouth corners, shoulders, elbows, wrists
HAND0, HAND1 = slice(33, 54), slice(54, 75)
FEAT_DIM = 2 * (len(BODY_IDX) + 42) + 2 * 42 + 2      # 192


def fill_gaps(kps: np.ndarray) -> np.ndarray:
    """Linearly interpolate each hand across frames where it was missed.

    kps: (T, 75, 3). Interpolated frames get presence 0.5 so the model can
    tell them from real detections. Frames before the first / after the last
    detection copy the nearest detection.
    """
    kps = kps.astype(np.float32).copy()
    t = np.arange(kps.shape[0])
    for sl in (HAND0, HAND1):
        present = kps[:, sl.start, 2] > 0.5
        if present.all() or not present.any():
            continue
        src = t[present]
        for j in range(sl.start, sl.stop):
            for c in (0, 1):
                kps[~present, j, c] = np.interp(t[~present], src, kps[present, j, c])
        kps[~present, sl, 2] = 0.5
    return kps


def body_frame(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Robust (over the clip) mid-shoulder centre and shoulder width."""
    ls, rs = kps[:, 11], kps[:, 12]
    ok = (ls[:, 2] > 0.3) & (rs[:, 2] > 0.3)
    if ok.any():
        centre = np.median((ls[ok, :2] + rs[ok, :2]) / 2, axis=0)
        width = float(np.median(np.linalg.norm(ls[ok, :2] - rs[ok, :2], axis=1)))
    else:
        centre, width = np.array([0.5, 0.5], np.float32), 0.3
    return centre, max(width, 0.05)


def features(kps: np.ndarray) -> np.ndarray:
    """(T, 75, 3) keypoints -> (T, 192) features."""
    kps = fill_gaps(kps)
    centre, width = body_frame(kps)
    body_pts = np.concatenate([kps[:, BODY_IDX], kps[:, HAND0], kps[:, HAND1]], axis=1)  # (T, 53, 3)
    body = (body_pts[..., :2] - centre) / width
    body[body_pts[..., 2] <= 0] = 0.0
    shapes, flags = [], []
    for sl in (HAND0, HAND1):
        h = kps[:, sl]
        rel = h[..., :2] - h[:, :1, :2]
        size = np.linalg.norm(rel, axis=-1).max(axis=1, keepdims=True)[..., None]
        rel = np.where(size > 1e-4, rel / np.maximum(size, 1e-4), 0.0)
        rel[h[:, 0, 2] <= 0] = 0.0
        shapes.append(rel.reshape(len(h), -1))
        flags.append(h[:, 0, 2:3])
    return np.concatenate([body.reshape(len(kps), -1), *shapes, *flags], axis=1).astype(np.float32)


def augment(kps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Keypoint-space augmentation. No mirroring: that would swap the dominant hand."""
    kps = kps.astype(np.float32).copy()
    t = len(kps)
    # Random affine about the image centre: rotation, scale, shear, shift.
    a = np.deg2rad(rng.uniform(-12, 12))
    s = rng.uniform(0.85, 1.15)
    sh = rng.uniform(-0.1, 0.1)
    m = s * np.array([[np.cos(a), -np.sin(a) + sh], [np.sin(a), np.cos(a)]], np.float32)
    shift = rng.uniform(-0.06, 0.06, 2).astype(np.float32)
    vis = kps[..., 2] > 0
    xy = (kps[..., :2] - 0.5) @ m.T + 0.5 + shift
    xy += rng.normal(0, 0.004, xy.shape).astype(np.float32)
    kps[..., :2] = np.where(vis[..., None], xy, 0.0)
    # Speed change: resample the sequence 0.8x-1.2x with a random start.
    span = min(t - 1, (t - 1) * rng.uniform(0.8, 1.2))
    start = rng.uniform(0, t - 1 - span)
    idx = np.linspace(start, start + span, t).round().astype(int)
    kps = kps[idx]
    # Occasionally drop a hand in a few frames (simulates detector misses).
    for sl in (HAND0, HAND1):
        drop = rng.random(t) < 0.1
        kps[drop, sl] = 0.0
    return kps


# BlazePose left/right landmark pairs, for mirroring
_LR = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]


def mirror(kps: np.ndarray) -> np.ndarray:
    """The same sign made by a left-handed signer: flip x and swap the left/right landmarks and hands."""
    out = kps.copy()
    for a, b in _LR:
        out[:, [a, b]] = kps[:, [b, a]]
    out[:, HAND0], out[:, HAND1] = kps[:, HAND1], kps[:, HAND0]
    out[..., 0] = np.where(out[..., 2] > 0, 1 - out[..., 0], 0.0)
    return out


def is_signing(k: np.ndarray) -> bool:
    """Is a hand raised in this frame? Resting hands hang about two shoulder widths below the shoulders."""
    seen = [h for h in (HAND0, HAND1) if k[h.start, 2] > 0]
    if not seen:
        return False
    if k[11, 2] <= 0.3 or k[12, 2] <= 0.3:
        return True
    y, w = (k[11, 1] + k[12, 1]) / 2, max(float(np.linalg.norm(k[11, :2] - k[12, :2])), 0.05)
    return any(k[h.start, 1] < y + 1.5 * w for h in seen)


def trim(kps: np.ndarray) -> np.ndarray:
    """Cut the pauses before and after the sign (the website does the same), stretched back to T frames."""
    t = len(kps)
    up = [i for i in range(t) if is_signing(kps[i])]
    if len(up) < 3:
        return kps
    return kps[np.linspace(max(up[0] - 1, 0), min(up[-1] + 1, t - 1), t).round().astype(int)]


def prefix(kps: np.ndarray, frac: float) -> np.ndarray:
    """The first `frac` of the sign, stretched back to T frames (what a live camera has seen so far)."""
    t = len(kps)
    return kps[np.linspace(0, frac * (t - 1), t).round().astype(int)]


def augment_robust(kps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """augment() plus unfinished signs, left-handed signers and a turned camera."""
    if rng.random() < 0.5:
        kps = prefix(kps, rng.uniform(0.35, 1.0))
    if rng.random() < 0.3:
        kps = mirror(kps)
    kps = kps.astype(np.float32).copy()
    vis = kps[..., 2] > 0
    kps[..., 0] = np.where(vis, (kps[..., 0] - 0.5) * rng.uniform(0.75, 1.15) + 0.5, 0.0)
    return augment(kps, rng)


def load_pose(ckpt_path, map_location: str = "cpu") -> tuple["PoseClassifier", dict]:
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    a = ck["args"]
    m = PoseClassifier(ck["num_classes"], dim=a["dim"], depth=a["depth"], dropout=a["dropout"],
                       max_len=max(32, ck["frames"]))
    m.load_state_dict(ck["model"])
    return m.eval(), {"classes": ck["classes"], "n_frames": ck["frames"]}


class PoseClassifier(nn.Module):
    """Linear embedding of each frame's 192 features + temporal transformer."""

    def __init__(self, num_classes: int, dim: int = 256, depth: int = 4, heads: int = 8,
                 dropout: float = 0.2, max_len: int = 32, in_dim: int = FEAT_DIM) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.head = TemporalTransformerHead(dim, num_classes, max_len=max_len, depth=depth,
                                            heads=heads, dropout=dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        return self.head(self.embed(x), return_attn=return_attn)
