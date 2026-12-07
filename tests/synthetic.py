"""Synthetic INCLUDE-shaped dataset for tests.

Every class shows the *same* object; classes differ only in the direction it
moves. Single frames are therefore ambiguous and order-blind averaging cannot
separate the classes, while a temporal model can: a miniature version of the
static-vs-dynamic sign problem the project is about.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# (category, label, motion vector per frame in px)
CLASSES = [
    ("Actions", "1. up", (0, -6)),
    ("Actions", "2. down", (0, 6)),
    ("Directions", "3. left", (-6, 0)),
    ("Directions", "4. right", (6, 0)),
]


def make_video(path: Path, motion: tuple[int, int], rng: np.random.Generator,
               n: int = 40, size: tuple[int, int] = (320, 240), fps: int = 20) -> None:
    w, h = size
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    bg = rng.integers(40, 90, size=3).tolist()
    cx = w / 2 - motion[0] * n / 2 + rng.normal(0, 8)
    cy = h / 2 - motion[1] * n / 2 + rng.normal(0, 8)
    for i in range(n):
        img = np.full((h, w, 3), bg, np.uint8)
        x, y = int(cx + motion[0] * i), int(cy + motion[1] * i)
        cv2.rectangle(img, (x - 18, y - 18), (x + 18, y + 18), (230, 200, 60), -1)
        img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
        wr.write(img)
    wr.release()


def build(root: Path, videos_per_class: int = 8, test_per_class: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vroot = root / "videos"
    tr, te = [], []
    for cat, label, motion in CLASSES:
        d = vroot / cat / label
        d.mkdir(parents=True, exist_ok=True)
        for k in range(videos_per_class):
            name = f"MVI_{abs(hash((label, k))) % 10000:04d}_{k}.avi"
            make_video(d / name, motion, rng)
            (te if k < test_per_class else tr).append(f"{cat}/{label}/{name}")
    pd.DataFrame({"filepath": tr}).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"filepath": te}).to_csv(root / "test.csv", index=False)
    return {"video_root": vroot, "train_csv": root / "train.csv", "test_csv": root / "test.csv"}
