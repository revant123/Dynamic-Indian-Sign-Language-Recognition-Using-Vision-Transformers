"""The temporal head must solve a task that order-blind mean pooling provably cannot.

Each 'video' is a trajectory through feature space: classes share the same set
of positions but visit them in different orders (forward vs reverse, along
two axes). The mean over time is identical for every class, so mean pooling
sits at chance; a working temporal head should be near-perfect.
"""
from __future__ import annotations

import numpy as np
import torch

from islvit import train_temporal


def _make(n_per_class: int, rng: np.random.Generator, t: int = 16, d: int = 32):
    proj = torch.from_numpy(np.random.default_rng(123).normal(size=(2, d))).float()
    xs, ys = [], []
    s = np.linspace(-1, 1, t)
    paths = [np.stack([s, 0 * s], 1), np.stack([-s, 0 * s], 1),   # right / left
             np.stack([0 * s, s], 1), np.stack([0 * s, -s], 1)]   # down / up
    for c, p in enumerate(paths):
        for _ in range(n_per_class):
            traj = torch.from_numpy(p + rng.normal(0, 0.15, p.shape)).float()
            xs.append(traj @ proj + 0.1 * torch.randn(t, d))
            ys.append(c)
    return torch.stack(xs).half(), torch.tensor(ys)


def test_transformer_beats_mean_pool_on_order_only_task(tmp_path):
    rng = np.random.default_rng(0)
    data = {"classes": ["right", "left", "down", "up"], "dim": 32, "backbone": "synthetic"}
    for split, n in (("train", 60), ("val", 15), ("test", 25)):
        f, y = _make(n, rng)
        data[split] = {"feats": f, "y": y, "video_ids": [f"{split}{i}" for i in range(len(y))]}
    path = tmp_path / "f.pt"
    torch.save(data, path)

    common = ["--features", str(path), "--epochs", "40", "--patience", "40", "--bs", "16", "--lr", "1e-3"]
    tf = train_temporal.main(common + ["--out", str(tmp_path / "tf"), "--head", "transformer"])
    gru = train_temporal.main(common + ["--out", str(tmp_path / "gru"), "--head", "gru"])
    mp = train_temporal.main(common + ["--out", str(tmp_path / "mean"), "--head", "mean"])
    print(f"order-only task: transformer {tf['test']['top1']:.2f}, gru {gru['test']['top1']:.2f}, "
          f"mean {mp['test']['top1']:.2f}")
    assert tf["test"]["top1"] >= 0.9
    assert gru["test"]["top1"] >= 0.9
    assert mp["test"]["top1"] <= 0.5
