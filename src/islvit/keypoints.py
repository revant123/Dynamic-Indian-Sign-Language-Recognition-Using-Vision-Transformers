"""Body + hand keypoints for the pose stream.

Each frame becomes a (75, 3) array:

    rows  0-32  BlazePose body landmarks          (x, y, visibility)
    rows 33-53  hand nearest the body's LEFT wrist  (x, y, presence)
    rows 54-74  hand nearest the body's RIGHT wrist (x, y, presence)

x, y are normalised image coordinates (0-1) of the 224x224 signer crop.
Keypoints are extracted from the *same cropped frames* the ViT sees, both
in training (from the extracted frames) and live (from the live crop), so
the two streams always agree on framing.

Hands are assigned to slots by distance to the body's wrist landmarks, not
by MediaPipe's handedness label: the label assumes a mirrored selfie image
and flips easily between frames, while wrist proximity is stable.

    python -m islvit.keypoints --manifest data/include50.csv \
        --frames-dir /kaggle/tmp/frames16 --out runs/keypoints16.npz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data.pose import POSE_URL, _model, _mp_image

HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
N_POSE, N_HAND = 33, 21
N_POINTS = N_POSE + 2 * N_HAND          # 75
L_WRIST, R_WRIST = 15, 16               # BlazePose indices
HAND_SLOTS = (slice(33, 54), slice(54, 75))


class KeypointExtractor:
    """frame_bgr -> (75, 3) float32. Missing parts are zeros (presence/visibility 0)."""

    def __init__(self, video: bool = False) -> None:
        from mediapipe.tasks.python import BaseOptions, vision
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.video = video
        self._t = 0
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(POSE_URL)), running_mode=mode,
            num_poses=1, min_pose_detection_confidence=0.5))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(HAND_URL)), running_mode=mode,
            num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4))

    def __call__(self, frame_bgr: np.ndarray, t_ms: int | None = None) -> np.ndarray:
        img = _mp_image(frame_bgr)
        if self.video:
            self._t = max(self._t + 1, int(t_ms) if t_ms is not None else self._t + 33)
            pr, hr = self.pose.detect_for_video(img, self._t), self.hands.detect_for_video(img, self._t)
        else:
            pr, hr = self.pose.detect(img), self.hands.detect(img)
        out = np.zeros((N_POINTS, 3), np.float32)
        if pr.pose_landmarks:
            out[:N_POSE] = [(l.x, l.y, l.visibility if l.visibility is not None else 1.0)
                            for l in pr.pose_landmarks[0]]
        hands = [np.array([(l.x, l.y) for l in h], np.float32) for h in (hr.hand_landmarks or [])]
        for slot, hand in zip(assign_slots(hands, out[:N_POSE]), hands):
            if slot is not None:
                out[HAND_SLOTS[slot], :2] = hand
                out[HAND_SLOTS[slot], 2] = 1.0
        return out


def assign_slots(hands: list[np.ndarray], pose: np.ndarray) -> list[int | None]:
    """Give each detected hand slot 0 (body-left wrist) or 1 (body-right wrist)."""
    if not hands:
        return []
    wrists = [pose[L_WRIST], pose[R_WRIST]]
    have_pose = all(w[2] > 0.1 for w in wrists)
    if have_pose:
        cost = np.array([[np.linalg.norm(h[0] - w[:2]) for w in wrists] for h in hands])
    else:
        # Without a body, the person's left hand appears on the image's right (camera not mirrored).
        cost = np.array([[1 - h[0, 0], h[0, 0]] for h in hands])
    if len(hands) == 1:
        return [int(cost[0].argmin())]
    a = cost[0, 0] + cost[1, 1]
    b = cost[0, 1] + cost[1, 0]
    slots = [0, 1] if a <= b else [1, 0]
    return slots + [None] * (len(hands) - 2)


_EXT: KeypointExtractor | None = None


def _init() -> None:
    global _EXT
    _EXT = KeypointExtractor()


def _video_kps(args) -> tuple[str, np.ndarray]:
    vid, frames_dir, t = args
    arr = np.zeros((t, N_POINTS, 3), np.float32)
    for i in range(t):
        img = cv2.imread(str(Path(frames_dir) / "frames" / vid / f"{i:02d}.jpg"))
        if img is not None:
            arr[i] = _EXT(img)
    return vid, arr


def extract(manifest: str, frames_dir: str, out: str, t: int = 16, workers: int = 4) -> dict:
    vids = pd.read_csv(manifest)["video_id"].tolist()
    jobs = [(v, frames_dir, t) for v in vids]
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x
    res = {}
    if workers > 1:
        # not multiprocessing.Pool: it restarts workers forever if _init fails, so the run would hang
        with ProcessPoolExecutor(workers, initializer=_init) as pool:
            for vid, arr in tqdm(pool.map(_video_kps, jobs, chunksize=4), total=len(jobs)):
                res[vid] = arr
    else:
        _init()
        for j in tqdm(jobs):
            vid, arr = _video_kps(j)
            res[vid] = arr
    kps = np.stack([res[v] for v in vids]).astype(np.float16)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, kps=kps, video_ids=np.array(vids))
    stats = {
        "videos": len(vids),
        "frames_with_body": float((kps[:, :, 11, 2] > 0.5).mean()),
        "frames_with_hand_slot0": float((kps[:, :, 33, 2] > 0).mean()),
        "frames_with_hand_slot1": float((kps[:, :, 54, 2] > 0).mean()),
        "frames_with_any_hand": float(((kps[:, :, 33, 2] > 0) | (kps[:, :, 54, 2] > 0)).mean()),
    }
    print(f"[keypoints] saved {out} {tuple(kps.shape)}; " + ", ".join(f"{k} {v:.1%}" if isinstance(v, float) else f"{k} {v}"
                                                            for k, v in stats.items()))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    extract(a.manifest, a.frames_dir, a.out, a.frames, a.workers)


if __name__ == "__main__":
    main()
