"""Turn each video into T uniformly sampled, signer-cropped frames.

Output layout (one folder per video, named by manifest video_id):

    <out>/frames/v00012/00.jpg ... 15.jpg
    <out>/extract_log.csv      (source frame count, fps, duration, crop box)

Design choices (each one is something the panel or a reviewer may ask about):

* Uniform sampling over the *whole* clip, trimming a few percent at each end
  where the signer's hands are usually resting. This keeps the label noise of
  frame-level training down.
* One crop box per video (the union of upper-body landmarks over all sampled
  frames), so the crop does not jitter between frames and the temporal head
  sees real hand motion rather than camera motion.
* No horizontal flip anywhere: flipping swaps the dominant hand.
* If MediaPipe is missing or finds no person, fall back to a centred square
  crop and record it in the log, so the effect can be reported.
"""
from __future__ import annotations

import argparse
import csv
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Pose landmarks that bound the signing space: nose, eyes, ears, shoulders,
# elbows, wrists, hand points, hips.
SIGNING_LANDMARKS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]

_POSE = None  # one MediaPipe detector per worker process: frame_bgr -> 33 (x, y, vis) or None


def _init_worker(use_crop: bool) -> None:
    global _POSE
    if not use_crop:
        return
    from .pose import pose_detector
    _POSE, api = pose_detector()
    if _POSE is None:
        print("[extract] MediaPipe unavailable; using centre crop")


def sample_indices(n_frames: int, t: int, trim: float = 0.05) -> np.ndarray:
    """T indices spread evenly over [trim, 1-trim] of the clip (repeats if the clip is short)."""
    if n_frames <= 0:
        raise ValueError("empty video")
    lo = int(np.floor(trim * (n_frames - 1)))
    hi = int(np.ceil((1 - trim) * (n_frames - 1)))
    if hi <= lo:
        lo, hi = 0, n_frames - 1
    return np.linspace(lo, hi, t).round().astype(int)


def read_frames(path: str, idx: np.ndarray, max_side: int = 640) -> tuple[list[np.ndarray], int, float]:
    """Read the requested frames sequentially (seeking in .MOV files is unreliable)."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    wanted = {int(i) for i in idx}
    got: dict[int, np.ndarray] = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            h, w = frame.shape[:2]
            s = max_side / max(h, w)
            if s < 1:
                frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            got[i] = frame
        i += 1
        if i > max(wanted):
            break
    cap.release()
    if not got:
        raise RuntimeError(f"could not decode {path}")
    # If the header frame count was wrong, reuse the nearest decoded frame.
    keys = np.array(sorted(got))
    frames = [got[int(keys[np.abs(keys - j).argmin()])] for j in idx]
    return frames, n, fps


def signing_points(lms, h: int, w: int) -> list[tuple[float, float]]:
    """Pixel coordinates of the visible signing-space landmarks of one frame."""
    if not lms:
        return []
    return [(lms[k][0] * w, lms[k][1] * h) for k in SIGNING_LANDMARKS if lms[k][2] > 0.5]


def box_from_points(pts: list[tuple[float, float]], h: int, w: int,
                    margin: float = 0.15) -> tuple[int, int, int, int] | None:
    """Square box around the union of landmark points, with margin and head room.

    Shared by training (extract_frames) and the live recogniser so both crop
    the signer identically.
    """
    if len(pts) < 4:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    # Head room: the nose landmark sits below the top of the head.
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.05 * side
    side = min(side, max(h, w))
    return (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))


def signer_box(frames: list[np.ndarray], margin: float = 0.15) -> tuple[int, int, int, int] | None:
    """Square box around the union of visible upper-body landmarks over all frames."""
    if _POSE is None:
        return None
    h, w = frames[0].shape[:2]
    pts: list[tuple[float, float]] = []
    for f in frames[:: max(1, len(frames) // 8)]:  # ~8 frames is enough for a stable box
        pts += signing_points(_POSE(f), h, w)
    return box_from_points(pts, h, w, margin)


def centre_box(h: int, w: int) -> tuple[int, int, int, int]:
    s = min(h, w)
    return ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)


def crop_resize(frame: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    """Crop (padding with black where the box leaves the image) and resize."""
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def process_video(row: dict, video_root: str, out_dir: str, t: int, size: int,
                  use_crop: bool, overwrite: bool) -> dict:
    vid_dir = Path(out_dir) / "frames" / row["video_id"]
    log = {"video_id": row["video_id"], "ok": 0, "n_src": 0, "fps": 0.0,
           "duration_s": 0.0, "crop": "", "box": ""}
    if not overwrite and vid_dir.exists() and len(list(vid_dir.glob("*.jpg"))) == t:
        log.update(ok=1, crop="cached")
        return log
    src = str(Path(video_root) / row["rel_path"])
    try:
        cap = cv2.VideoCapture(src)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        idx = sample_indices(n, t)
        frames, n, fps = read_frames(src, idx)
        box = signer_box(frames) if use_crop else None
        kind = "pose" if box else "centre"
        if box is None:
            box = centre_box(*frames[0].shape[:2])
        vid_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(str(vid_dir / f"{i:02d}.jpg"), crop_resize(f, box, size),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        log.update(ok=1, n_src=n, fps=round(fps, 2), duration_s=round(n / fps, 3) if fps else 0.0,
                   crop=kind, box=",".join(map(str, box)))
    except Exception as e:
        log["crop"] = f"error: {e}"
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--no-crop", action="store_true", help="centre crop only (ablation)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    rows = pd.read_csv(a.manifest).to_dict("records")
    fn = partial(process_video, video_root=a.video_root, out_dir=a.out, t=a.frames,
                 size=a.size, use_crop=not a.no_crop, overwrite=a.overwrite)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    logs = []
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x
    if a.workers > 1:
        with Pool(a.workers, initializer=_init_worker, initargs=(not a.no_crop,)) as pool:
            for lg in tqdm(pool.imap_unordered(fn, rows), total=len(rows)):
                logs.append(lg)
    else:
        _init_worker(not a.no_crop)
        for r in tqdm(rows):
            logs.append(fn(r))

    log_path = Path(a.out) / "extract_log.csv"
    with open(log_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(logs[0]))
        wr.writeheader()
        wr.writerows(sorted(logs, key=lambda d: d["video_id"]))
    lg = pd.DataFrame(logs)
    print(f"[extract] ok {lg.ok.sum()}/{len(lg)}; crop types: {lg.crop.str.split(':').str[0].value_counts().to_dict()}")
    if (lg.duration_s > 0).any():
        d = lg.loc[lg.duration_s > 0, "duration_s"]
        print(f"[extract] clip duration mean {d.mean():.2f}s, median {d.median():.2f}s, range {d.min():.2f}-{d.max():.2f}s")


if __name__ == "__main__":
    main()
