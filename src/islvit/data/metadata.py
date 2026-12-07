"""Build the video manifest for INCLUDE / INCLUDE-50.

The manifest is a CSV with one row per *video*:

    video_id, rel_path, category, label, class_key, label_idx, split, signer

Every later step (frame extraction, datasets, splits) works from this file, so
the train/val/test assignment is fixed at the video level before a single frame
is extracted. That is what makes the pipeline leakage-free by design.

Sources, in order of preference:
  1. The Hugging Face metadata mirror ``ai4bharat/INCLUDE`` (paths, labels,
     ``include_50`` flag, official train/test split).
  2. A local scan of an extracted INCLUDE folder plus the official split CSVs
     from Zenodo.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}
MANIFEST_COLUMNS = [
    "video_id", "rel_path", "category", "label", "class_key",
    "label_idx", "split", "signer",
]


def clean_label(raw: str) -> str:
    """'50. Yellow' -> 'Yellow'; '2. quiet' -> 'quiet'."""
    return re.sub(r"^\s*\d+\s*\.\s*", "", str(raw)).strip()


def norm_key(path: str) -> str:
    """Normalise a video path to 'label/filename' (lower-case, cleaned label).

    The same video can appear as 'Colours/50. Yellow/MVI_5194.MOV' in one
    source and './Colours/50. Yellow/MVI_5194.MOV' or with a different
    category prefix in another, so matching on the last two components is the
    most robust choice.
    """
    parts = Path(str(path).replace("\\", "/")).parts
    if len(parts) < 2:
        return parts[-1].lower()
    return f"{clean_label(parts[-2]).lower()}/{parts[-1].lower()}"


def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["label"].map(clean_label)
    df["class_key"] = df["category"].astype(str) + "/" + df["label"]
    classes = sorted(df["class_key"].unique())
    df["label_idx"] = df["class_key"].map({c: i for i, c in enumerate(classes)})
    df["video_id"] = [f"v{i:05d}" for i in range(len(df))]
    if "signer" not in df:
        df["signer"] = -1
    return df[MANIFEST_COLUMNS].reset_index(drop=True)


def from_huggingface(subset: str = "include50") -> pd.DataFrame:
    """Read the metadata mirror. Needs internet and the `datasets` package."""
    from datasets import load_dataset  # imported lazily: optional dependency

    ds = load_dataset("ai4bharat/INCLUDE")
    rows = []
    for split_name, split in ds.items():
        for r in split:
            if subset == "include50" and not r["include_50"]:
                continue
            rows.append({
                "rel_path": r["video_path"],
                "category": r["parent_label"],
                "label": r["label"],
                "split": "test" if "test" in split_name else "train",
            })
    if not rows:
        raise RuntimeError("No rows read from ai4bharat/INCLUDE")
    return _finalise(pd.DataFrame(rows))


def _read_split_csv(path: Path) -> set[str]:
    """Return the normalised keys of all videos listed in an official split CSV.

    Column names have varied between releases, so take the first column whose
    values look like video paths.
    """
    df = pd.read_csv(path)
    for col in df.columns:
        vals = df[col].astype(str)
        if vals.str.lower().str.contains(r"\.(?:mov|mp4|avi|mkv)$").mean() > 0.5:
            return {norm_key(v) for v in vals}
    raise ValueError(f"Could not find a video-path column in {path}")


def from_local(root: str | Path, train_csv: str | Path | None,
               test_csv: str | Path | None, classes: list[str] | None = None) -> pd.DataFrame:
    """Scan an extracted INCLUDE tree: <root>/<Category>/<N. label>/<video>."""
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        rel = p.relative_to(root)
        if len(rel.parts) < 3:
            continue
        rows.append({"rel_path": str(rel), "category": rel.parts[-3], "label": rel.parts[-2]})
    if not rows:
        raise RuntimeError(f"No videos found under {root}")
    df = pd.DataFrame(rows)
    if classes is not None:
        wanted = {c.lower() for c in classes}
        df = df[df["label"].map(clean_label).str.lower().isin(wanted)]

    df["split"] = "unassigned"
    if train_csv and test_csv:
        tr, te = _read_split_csv(Path(train_csv)), _read_split_csv(Path(test_csv))
        keys = df["rel_path"].map(norm_key)
        df.loc[keys.isin(tr), "split"] = "train"
        df.loc[keys.isin(te), "split"] = "test"
        n_un = (df["split"] == "unassigned").sum()
        if n_un:
            print(f"[metadata] {n_un} local videos are in neither split CSV; dropping them")
            df = df[df["split"] != "unassigned"]
    return _finalise(df)


def carve_validation(df: pd.DataFrame, frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Move a stratified `frac` of each class's *training videos* to 'val'.

    INCLUDE ships no validation split. We never tune on the test set, so model
    selection (best epoch, hyper-parameters) uses these held-out videos only.
    At least one video per class goes to val when the class has >= 3 videos.
    """
    df = df.copy()
    rng = np.random.default_rng(seed)
    for _, g in df[df["split"] == "train"].groupby("label_idx"):
        n = len(g)
        k = max(1, int(round(frac * n))) if n >= 3 else 0
        if k:
            df.loc[rng.choice(g.index.to_numpy(), size=k, replace=False), "split"] = "val"
    return df


def signer_split(df: pd.DataFrame, test_signers: list[int], val_frac: float = 0.1,
                 seed: int = 42) -> pd.DataFrame:
    """Unseen-signer protocol: every video by `test_signers` is test; the rest train/val.

    Requires a filled `signer` column (see `islvit.data.signers`).
    """
    if (df["signer"] < 0).any():
        raise ValueError("signer column has unlabelled rows; run the signer labelling step first")
    df = df.copy()
    df["split"] = np.where(df["signer"].isin(test_signers), "test", "train")
    return carve_validation(df, val_frac, seed)


def summarise(df: pd.DataFrame) -> str:
    counts = df["split"].value_counts().to_dict()
    per_class = df[df.split == "train"].groupby("label_idx").size()
    return (f"{df['label_idx'].nunique()} classes, {len(df)} videos {counts}; "
            f"train videos/class min={per_class.min()} median={int(per_class.median())} max={per_class.max()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the INCLUDE video manifest")
    ap.add_argument("--out", required=True, help="output manifest CSV")
    ap.add_argument("--source", choices=["hf", "local"], default="hf")
    ap.add_argument("--subset", choices=["include50", "include"], default="include50")
    ap.add_argument("--root", help="extracted INCLUDE root (for --source local)")
    ap.add_argument("--train-csv")
    ap.add_argument("--test-csv")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.source == "hf":
        df = from_huggingface(a.subset)
    else:
        df = from_local(a.root, a.train_csv, a.test_csv)
    df = carve_validation(df, a.val_frac, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[metadata] wrote {a.out}: {summarise(df)}")


if __name__ == "__main__":
    main()
