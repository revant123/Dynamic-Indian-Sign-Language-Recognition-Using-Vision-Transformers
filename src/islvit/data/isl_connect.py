"""Real-world clips from ISL-Connect (15 Deaf signers, CC BY 4.0, arXiv 2612.32802), read the way the website reads video.

    python -m islvit.data.isl_connect --manifest data/include50.csv --outside data/outside.csv \
        --outside-keypoints runs/outside16.npz --cache runs/isl_connect

Adds the clips to both outside files. Each video (~17 MB) is deleted once its points are saved, and finished clips
are skipped, so the command can be run again after a stop. Signers never cross between train, val and test.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..models.pose import is_signing

HUB = "https://huggingface.co/{}datasets/bsenselab/ISL-Connect-videos"
VAL, TEST = {"user005", "user011"}, {"user003", "user008", "user013"}
PER_SIGNER = {"train": 4, "val": 2, "test": 3}           # clips per word and signer
# ISL-Connect spelling -> INCLUDE-50 word. "You" and "Fall" are left out: there they mean one person and "to fall".
ALIASES = {"Big": "big large", "Large": "big large", "Small": "small little", "Little": "small little",
           "Birds": "Bird", "Goodmorning": "Good Morning", "Thankyou": "Thank you", "Shop": "Store or Shop"}
SKIP = {"You", "Fall"}


def choose(files: list[str], labels: dict[str, int]) -> pd.DataFrame:
    """Pick the same clips every time: PER_SIGNER for each word and signer."""
    lower = {k.lower(): k for k in labels}
    groups = defaultdict(list)
    for f in files:
        if not f.endswith(".mp4"):
            continue
        user, name = f.split("/")
        word = name.split("__")[0]
        label = ALIASES.get(word) or lower.get(word.lower())
        if label and word not in SKIP:
            groups[user, label].append(f)
    rng, rows = random.Random(0), []
    for (user, label), clips in sorted(groups.items()):
        split = "val" if user in VAL else "test" if user in TEST else "train"
        for f in rng.sample(sorted(clips), min(PER_SIGNER[split], len(clips))):
            rows.append({"video_id": "islc_" + f[:-4].replace("/", "_"), "rel_path": f, "label": label,
                         "label_idx": labels[label], "split": split, "source": "isl_connect"})
    return pd.DataFrame(rows)


_EXT = None


def _init() -> None:
    global _EXT
    from ..keypoints import KeypointExtractor
    cv2.setNumThreads(1)
    _EXT = KeypointExtractor(video=True)


def signed_part(times: np.ndarray, kps: np.ndarray, t: int = 16) -> np.ndarray | None:
    """Same as analyse() and sample() in web/: from 0.3 s before the hands go up to 0.3 s after they go down."""
    up = [i for i, k in enumerate(kps) if is_signing(k)]
    if len(up) < 3:
        return None
    keep = np.flatnonzero((times >= times[up[0]] - 0.3) & (times <= times[up[-1]] + 0.3))
    want = np.linspace(times[keep[0]], times[keep[-1]], t)
    return kps[keep[np.abs(times[keep][None] - want[:, None]).argmin(1)]]


def track(path: str, rate: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Times (s) and points (N, 75, 3) of a whole video."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, i, times, kps = max(1, round(fps / rate)), 0, [], []
    while cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if ok:
                h, w = img.shape[:2]
                s = 640 / max(h, w)
                k = _EXT(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img,
                         t_ms=_EXT._t + round(1000 * step / fps))
                k[..., 0] = np.where(k[..., 2] > 0, (k[..., 0] - 0.5) * w / h + 0.5, 0)   # true distances
                times.append(i / fps)
                kps.append(k)
        i += 1
    cap.release()
    return np.array(times), np.array(kps)


def read_points(path: str, rate: float = 12.0) -> np.ndarray | None:
    """(16, 75, 3) points of the signed part of a video, or None if no raised hands were found."""
    times, kps = track(path, rate)
    return signed_part(times, kps) if len(kps) else None


def fetch(rel: str, dest: Path, tries: int = 5) -> None:
    for n in range(tries):
        try:
            with urllib.request.urlopen(f"{HUB.format('')}/resolve/main/{urllib.parse.quote(rel)}", timeout=60) as r, \
                    open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except OSError:
            if n == tries - 1:
                raise
            time.sleep(5 * (n + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outside", required=True)
    ap.add_argument("--outside-keypoints", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--downloads", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.manifest)
    listing = cache / "files.json"
    if not listing.exists():
        with urllib.request.urlopen(HUB.format("api/"), timeout=120) as r:
            listing.write_text(json.dumps([s["rfilename"] for s in json.load(r)["siblings"]]))
    clips = choose(json.loads(listing.read_text()), dict(zip(m.label, m.label_idx)))
    print(f"[isl-connect] {len(clips)} clips, {clips.label.nunique()} words", clips.split.value_counts().to_dict(), flush=True)
    start, done = time.time(), []

    with ProcessPoolExecutor(a.workers, initializer=_init) as pool, tempfile.TemporaryDirectory() as tmp:
        def one(row) -> None:
            out = cache / f"{row.video_id}.npy"
            if not out.exists():
                mp4 = Path(tmp) / f"{row.video_id}.mp4"
                fetch(row.rel_path, mp4)
                k = pool.submit(read_points, str(mp4)).result()
                mp4.unlink()
                np.save(out, np.zeros(0) if k is None else k.astype(np.float16))
            done.append(1)
            if len(done) % 100 == 0:
                print(f"[isl-connect] {len(done)}/{len(clips)} in {time.time() - start:.0f}s", flush=True)
        # mixed order, so a partly finished run still covers every word and signer
        with ThreadPoolExecutor(a.downloads) as threads:
            list(threads.map(one, clips.sample(frac=1, random_state=0).itertuples()))

    pts = {v: np.load(cache / f"{v}.npy") for v in clips.video_id}
    seen = clips.video_id.map(lambda v: len(pts[v]) > 0)
    print(f"[isl-connect] no raised hands found in {(~seen).sum()} clips:", clips[~seen].split.value_counts().to_dict())
    clips = clips[seen]
    old, z = pd.read_csv(a.outside), np.load(a.outside_keypoints)
    old = old[old.source != "isl_connect"]
    pos = {v: i for i, v in enumerate(z["video_ids"])}
    kps = np.concatenate([z["kps"][[pos[v] for v in old.video_id]], np.stack([pts[v] for v in clips.video_id])])
    both = pd.concat([old, clips])
    np.savez_compressed(a.outside_keypoints, kps=kps.astype(np.float16), video_ids=both.video_id.to_numpy(str))
    both.to_csv(a.outside, index=False)


if __name__ == "__main__":
    main()
