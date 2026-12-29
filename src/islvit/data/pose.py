"""MediaPipe adapters that work with both MediaPipe APIs.

MediaPipe >= 0.10.30 (the only versions available for Python 3.13, e.g. on
Kaggle) removed the legacy ``mp.solutions`` API. The replacement is the Tasks
API, which needs a small model file downloaded once. These helpers try the
Tasks API first, then the legacy API, and return ``None`` if neither works,
so callers can fall back to a centre crop.

Both return landmarks/boxes in *normalised* image coordinates (0-1).
"""
from __future__ import annotations

import os
import shutil
import ssl
import urllib.request
from pathlib import Path
from typing import Callable

import certifi
import cv2
import numpy as np

MODEL_DIR = Path(os.environ.get("ISLVIT_MODEL_DIR", Path.home() / ".cache" / "islvit"))
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")

# (x, y, visibility) for each of the 33 BlazePose landmarks
PoseFn = Callable[[np.ndarray], "list[tuple[float, float, float]] | None"]
# (x0, y0, w, h) normalised face box
FaceFn = Callable[[np.ndarray], "tuple[float, float, float, float] | None"]


def _model(url: str) -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / url.rsplit("/", 1)[-1]
    if not path.exists():
        tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.part")   # workers may download at the same time
        # certifi: python.org builds on macOS have no CA certificates by default
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    return str(path)


def _mp_image(frame_bgr: np.ndarray):
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def pose_detector() -> tuple[PoseFn | None, str]:
    """Return (detect_fn, api_name). detect_fn(frame_bgr) -> 33 (x, y, vis) or None."""
    try:
        from mediapipe.tasks.python import BaseOptions, vision
        det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(POSE_URL)),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.5))

        def detect(frame):
            res = det.detect(_mp_image(frame))
            if not res.pose_landmarks:
                return None
            return [(lm.x, lm.y, lm.visibility if lm.visibility is not None else 1.0)
                    for lm in res.pose_landmarks[0]]
        return detect, "tasks"
    except Exception as e_tasks:
        try:
            import mediapipe as mp
            legacy = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                            min_detection_confidence=0.5)

            def detect(frame):
                res = legacy.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if not res.pose_landmarks:
                    return None
                return [(lm.x, lm.y, lm.visibility) for lm in res.pose_landmarks.landmark]
            return detect, "legacy"
        except Exception as e_legacy:
            print(f"[pose] MediaPipe unavailable (tasks: {e_tasks}; legacy: {e_legacy})")
            return None, "none"


def face_detector() -> tuple[FaceFn | None, str]:
    """Return (detect_fn, api_name). detect_fn(frame_bgr) -> normalised (x0, y0, w, h) or None."""
    try:
        from mediapipe.tasks.python import BaseOptions, vision
        det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=_model(FACE_URL)),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5))

        def detect(frame):
            res = det.detect(_mp_image(frame))
            if not res.detections:
                return None
            b = res.detections[0].bounding_box  # pixels
            h, w = frame.shape[:2]
            return (b.origin_x / w, b.origin_y / h, b.width / w, b.height / h)
        return detect, "tasks"
    except Exception as e_tasks:
        try:
            import mediapipe as mp
            legacy = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

            def detect(frame):
                res = legacy.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if not res.detections:
                    return None
                b = res.detections[0].location_data.relative_bounding_box
                return (b.xmin, b.ymin, b.width, b.height)
            return detect, "legacy"
        except Exception as e_legacy:
            print(f"[pose] MediaPipe face detector unavailable (tasks: {e_tasks}; legacy: {e_legacy})")
            return None, "none"


def main() -> None:
    """`python -m islvit.data.pose` : report which API works (used as a notebook check)."""
    img = np.full((240, 320, 3), 128, np.uint8)
    for name, fn in (("pose", pose_detector), ("face", face_detector)):
        det, api = fn()
        ok = det is not None
        if ok:
            det(img)  # make sure inference actually runs
        print(f"[pose] {name} detector: {'OK' if ok else 'UNAVAILABLE'} (api={api})")


if __name__ == "__main__":
    main()
