"""One picture of the hands -> letter or number. The same maths is in web/core.js (handFeatures)."""
from __future__ import annotations

import numpy as np
import torch.nn as nn

HANDS = (slice(33, 54), slice(54, 75))
HAND_FEAT = 170


def hand_features(k: np.ndarray) -> np.ndarray:
    """(N, 75, 3) points -> (N, 170): each hand's shape, both hands in one shared frame, and which hands were seen."""
    k = np.asarray(k, np.float32)
    on = np.stack([k[:, s.start, 2] > 0 for s in HANDS], 1)                       # (N, 2)
    h = np.stack([k[:, s, :2] for s in HANDS], 1)                                 # (N, 2, 21, 2)
    own = h - h[:, :, :1]
    own = own / np.maximum(np.linalg.norm(own, axis=-1).max(-1), 1e-4)[..., None, None]
    m = on[:, :, None, None]
    lo = np.where(m, h, np.inf).min((1, 2), keepdims=True)
    hi = np.where(m, h, -np.inf).max((1, 2), keepdims=True)
    lo, hi = np.where(np.isfinite(lo), lo, 0), np.where(np.isfinite(hi), hi, 0)
    both = (h - (lo + hi) / 2) / np.maximum((hi - lo).max(-1, keepdims=True), 1e-4)
    n = len(k)
    return np.concatenate([np.where(m, own, 0).reshape(n, -1), np.where(m, both, 0).reshape(n, -1), on], 1).astype(np.float32)


def hand_net(n_classes: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(HAND_FEAT, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 256), nn.GELU(),
                         nn.Dropout(0.3), nn.Linear(256, n_classes))
