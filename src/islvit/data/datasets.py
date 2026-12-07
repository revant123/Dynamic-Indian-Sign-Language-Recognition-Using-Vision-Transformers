"""PyTorch datasets over extracted frames.

* ``FrameDataset``  - one item per frame (stage 1: fine-tune the ViT on frames).
* ``ClipDataset``   - one item per video, a (T, C, H, W) clip (end-to-end eval,
                      feature extraction, real-time parity checks).
* ``random_frame_split`` - the deliberately *leaky* split used only for the
                      leakage experiment: frames of one video land in both
                      train and test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms import v2

from ..utils import IMAGENET_MEAN, IMAGENET_STD


def build_transform(train: bool, size: int = 224) -> v2.Compose:
    """Augmentation without horizontal flip (it would swap the dominant hand).

    torchvision v2 transforms draw one set of random parameters per call, so
    applying this to a whole (T, C, H, W) clip keeps the augmentation
    consistent across the frames of a clip.
    """
    ops: list = [v2.ToDtype(torch.float32, scale=True)]
    if train:
        ops += [
            v2.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            v2.ColorJitter(0.3, 0.3, 0.3, 0.05),
        ]
    else:
        ops += [v2.Resize((size, size), antialias=True)]
    ops += [v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return v2.Compose(ops)


def pick_frames(n_stored: int, n_use: int) -> np.ndarray:
    """Evenly choose n_use of the stored frames (16 -> 8 for the frame-count ablation)."""
    return np.linspace(0, n_stored - 1, n_use).round().astype(int)


def _frame_path(frames_dir: str | Path, video_id: str, i: int) -> Path:
    return Path(frames_dir) / "frames" / video_id / f"{i:02d}.jpg"


class FrameDataset(Dataset):
    """Each sample is a single frame labelled with its video's sign."""

    def __init__(self, items: list[tuple[str, int, int]], frames_dir: str | Path,
                 transform=None) -> None:
        self.items = items  # (video_id, frame_index, label)
        self.frames_dir = frames_dir
        self.transform = transform or build_transform(False)

    @classmethod
    def from_manifest(cls, df: pd.DataFrame, frames_dir, splits: list[str], n_stored: int = 16,
                      n_use: int = 16, transform=None) -> "FrameDataset":
        sel = df[df["split"].isin(splits)]
        idx = pick_frames(n_stored, n_use)
        items = [(r.video_id, int(i), int(r.label_idx)) for r in sel.itertuples() for i in idx]
        return cls(items, frames_dir, transform)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        vid, i, y = self.items[k]
        img = read_image(str(_frame_path(self.frames_dir, vid, i)))
        return self.transform(img), y


class ClipDataset(Dataset):
    """Each sample is all selected frames of one video: (T, C, H, W), label, video_id."""

    def __init__(self, df: pd.DataFrame, frames_dir: str | Path, splits: list[str],
                 n_stored: int = 16, n_use: int = 16, transform=None) -> None:
        self.df = df[df["split"].isin(splits)].reset_index(drop=True)
        self.frames_dir = frames_dir
        self.idx = pick_frames(n_stored, n_use)
        self.transform = transform or build_transform(False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, k: int):
        r = self.df.iloc[k]
        clip = torch.stack([read_image(str(_frame_path(self.frames_dir, r.video_id, int(i))))
                            for i in self.idx])
        return self.transform(clip), int(r.label_idx), r.video_id


def random_frame_split(df: pd.DataFrame, n_stored: int = 16, test_frac: float = 0.2,
                       seed: int = 42) -> tuple[list, list]:
    """LEAKY split for the leakage experiment only.

    Pools every frame of every video and splits frames at random, the way
    many image-based sign-language papers (and our earlier SignSpeak) did.
    Neighbouring frames of one clip are near-duplicates, so test accuracy is
    inflated. Compare against the video-level split to measure by how much.
    """
    items = [(r.video_id, i, int(r.label_idx)) for r in df.itertuples() for i in range(n_stored)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    n_test = int(round(test_frac * len(items)))
    test = [items[j] for j in perm[:n_test]]
    train = [items[j] for j in perm[n_test:]]
    return train, test


def video_overlap(train_items: list, test_items: list) -> float:
    """Fraction of test frames whose source video also contributes training frames."""
    tr = {v for v, _, _ in train_items}
    return float(np.mean([v in tr for v, _, _ in test_items])) if test_items else 0.0
