"""Real-time recogniser: webcam frames in, words out.

Train/serve parity is the point of this module:

* **Timing.** In training, the 16 frames of a clip span the whole 2-3 s sign.
  A naive "last 16 webcam frames" window covers ~0.5 s at 30 fps, so we keep
  the last ``window_s`` seconds of timestamped frames and sample 16 by time.
* **Framing.** Training frames were cropped to a square around the signer's
  upper body (BlazePose landmarks, shared ``box_from_points``). Live frames
  get the same crop, computed from the landmarks of the frames in the
  window, instead of a fixed centre crop.
* **Keypoints.** The pose stream's keypoints are extracted from the cropped
  224x224 frame, exactly as in training.
* Frames must NOT be mirrored before they reach the model (browsers only
  mirror the on-screen preview).

Streams: ``vit`` (DeiT + temporal head), ``pose`` (skeleton transformer),
or both, fused as w*log p_vit + (1-w)*log p_pose.
A motion gate skips inference when the signer is still, and a word is
emitted only after it wins ``stable_k`` consecutive predictions.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .data.extract_frames import box_from_points, centre_box, crop_resize, signing_points
from .utils import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class RecogniserConfig:
    n_frames: int = 16
    window_s: float = 2.5
    min_span_s: float = 1.5
    predict_every_s: float = 0.5
    min_prob: float = 0.5
    stable_k: int = 2
    motion_thresh: float = 1.5  # mean abs pixel difference (0-255) between sampled frames (used without keypoints)
    min_hand_frac: float = 0.25 # with keypoints: predict only if a hand is visible in >= this share of frames
    size: int = 224
    crop: str = "pose"          # "pose" (same as training) or "centre"


@dataclass
class FrameBuffer:
    """Timestamped items over the last `window_s` seconds."""
    window_s: float = 2.5
    frames: deque = field(default_factory=deque)

    def add(self, t: float, item) -> None:
        self.frames.append((t, item))
        while self.frames and t - self.frames[0][0] > self.window_s:
            self.frames.popleft()

    @property
    def span(self) -> float:
        return self.frames[-1][0] - self.frames[0][0] if len(self.frames) > 1 else 0.0

    def sample(self, n: int) -> list:
        """n items chosen uniformly by timestamp over the buffered window."""
        ts = np.array([t for t, _ in self.frames])
        targets = np.linspace(ts[0], ts[-1], n)
        idx = np.abs(ts[None, :] - targets[:, None]).argmin(1)
        return [self.frames[i][1] for i in idx]


def normalise(crops: list[np.ndarray]) -> torch.Tensor:
    mean = np.array(IMAGENET_MEAN, np.float32)
    std = np.array(IMAGENET_STD, np.float32)
    out = [(cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std for c in crops]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)  # (T, 3, H, W)


def preprocess(frames: list[np.ndarray], size: int = 224, box=None) -> torch.Tensor:
    """Crop (default: centre) and normalise a list of raw frames."""
    if box is None:
        box = centre_box(*frames[0].shape[:2])
    return normalise([crop_resize(f, box, size) for f in frames])


def motion_energy(frames: list[np.ndarray]) -> float:
    g = [cv2.cvtColor(cv2.resize(f, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1])]))


class Recogniser:
    def __init__(self, model: torch.nn.Module | None, classes: list[str],
                 cfg: RecogniserConfig | None = None, device: str | None = None,
                 pose_model: torch.nn.Module | None = None, weight_vit: float = 0.5) -> None:
        if model is None and pose_model is None:
            raise ValueError("need at least one of model (ViT) or pose_model")
        self.cfg = cfg or RecogniserConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval() if model is not None else None
        self.pose_model = pose_model.to(self.device).eval() if pose_model is not None else None
        self.weight_vit = weight_vit if (model is not None and pose_model is not None) else (1.0 if model else 0.0)
        self.classes = [c.split("/")[-1] for c in classes]
        self.buf = FrameBuffer(self.cfg.window_s)
        self._points = FrameBuffer(self.cfg.window_s)   # landmark points of recent frames, for the crop box
        self._body = None
        if self.cfg.crop == "pose":
            from .data.pose import pose_detector
            self._body, _ = pose_detector()
        self._kp = None
        if self.pose_model is not None:
            from .keypoints import KeypointExtractor
            self._kp = KeypointExtractor()
        self._last_pred_t = -1e9
        self._recent: deque = deque(maxlen=self.cfg.stable_k)
        self._last_word: str | None = None

    @property
    def mode(self) -> str:
        return "fusion" if self.model is not None and self.pose_model is not None else (
            "vit" if self.model is not None else "pose")

    def reset(self) -> None:
        self.buf.frames.clear()
        self._points.frames.clear()
        self._recent.clear()
        self._last_word = None

    def _box(self, frame: np.ndarray, t: float):
        h, w = frame.shape[:2]
        if self._body is not None:
            self._points.add(t, signing_points(self._body(frame), h, w))
            pts = [p for _, ps in self._points.frames for p in ps]
            box = box_from_points(pts, h, w)
            if box is not None:
                return box
        return centre_box(h, w)

    @torch.no_grad()
    def predict_items(self, items: list[tuple[np.ndarray, np.ndarray | None]]) -> np.ndarray:
        """items: (crop_bgr_224, keypoints or None) per sampled frame -> class probabilities."""
        logp = 0.0
        amp = self.device.type == "cuda"
        if self.model is not None and self.weight_vit > 0:
            clip = normalise([c for c, _ in items]).unsqueeze(0).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
                lv = self.model(clip).float()
            logp = logp + self.weight_vit * torch.log_softmax(lv, -1)
        if self.pose_model is not None and self.weight_vit < 1:
            from .models.pose import features
            f = torch.from_numpy(features(np.stack([k for _, k in items]))).unsqueeze(0).to(self.device)
            lp = self.pose_model(f).float()
            logp = logp + (1 - self.weight_vit) * torch.log_softmax(lp, -1)
        return torch.softmax(logp, -1)[0].cpu().numpy()

    def push(self, frame_bgr: np.ndarray, t: float | None = None) -> dict | None:
        """Add one raw (un-mirrored) frame. Returns a result dict when a prediction was made."""
        t = time.monotonic() if t is None else t
        c = self.cfg
        crop = crop_resize(frame_bgr, self._box(frame_bgr, t), c.size)
        kp = self._kp(crop) if self._kp is not None else None
        self.buf.add(t, (crop, kp))
        if self.buf.span < c.min_span_s or t - self._last_pred_t < c.predict_every_s:
            return None
        self._last_pred_t = t
        items = self.buf.sample(c.n_frames)
        energy = motion_energy([cr for cr, _ in items])
        kps = [k for _, k in items if k is not None]
        if kps:   # skeleton available: "is someone signing?" = is a hand visible
            hand_frac = float(np.mean([(k[33, 2] > 0) or (k[54, 2] > 0) for k in kps]))
            idle = hand_frac < c.min_hand_frac
        else:
            idle = energy < c.motion_thresh
        if idle:
            self._recent.clear()
            return {"t": t, "status": "idle", "motion": energy, "top": [], "word": None, "mode": self.mode}
        probs = self.predict_items(items)
        order = np.argsort(-probs)[:3]
        top = [(self.classes[i], float(probs[i])) for i in order]
        self._recent.append(top[0][0] if top[0][1] >= c.min_prob else None)
        word = None
        if (len(self._recent) == c.stable_k and self._recent[0] is not None
                and len(set(self._recent)) == 1 and self._recent[0] != self._last_word):
            word = self._last_word = self._recent[0]
        return {"t": t, "status": "sign", "motion": energy, "top": top, "word": word, "mode": self.mode}
