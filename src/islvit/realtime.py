"""Real-time recogniser: webcam frames in, words out.

Train/serve parity is the point of this module. In training, the 16 frames
of a clip are spread uniformly over the whole 2-3 s sign. A naive "last 16
webcam frames" window covers only ~0.5 s at 30 fps, so the model would see
motion at the wrong speed. Instead we keep the last ``window_s`` seconds of
timestamped frames and sample 16 uniformly *by time*, then crop and
normalise exactly as the extraction script did.

Also:
* frames must NOT be mirrored before they reach the model (browsers only
  mirror the on-screen preview; the raw camera frames are fine);
* a motion gate skips inference when the signer is still;
* a word is emitted only after it wins ``stable_k`` consecutive predictions
  above ``min_prob``, and is not repeated back to back.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .data.extract_frames import centre_box, crop_resize
from .utils import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class RecogniserConfig:
    n_frames: int = 16
    window_s: float = 2.5
    min_span_s: float = 1.5
    predict_every_s: float = 0.5
    min_prob: float = 0.5
    stable_k: int = 2
    motion_thresh: float = 4.0  # mean abs pixel difference (0-255) between sampled frames
    size: int = 224


@dataclass
class FrameBuffer:
    window_s: float = 2.5
    frames: deque = field(default_factory=deque)

    def add(self, t: float, frame_bgr: np.ndarray) -> None:
        self.frames.append((t, frame_bgr))
        while self.frames and t - self.frames[0][0] > self.window_s:
            self.frames.popleft()

    @property
    def span(self) -> float:
        return self.frames[-1][0] - self.frames[0][0] if len(self.frames) > 1 else 0.0

    def sample(self, n: int) -> list[np.ndarray]:
        """n frames chosen uniformly by timestamp over the buffered window."""
        ts = np.array([t for t, _ in self.frames])
        targets = np.linspace(ts[0], ts[-1], n)
        idx = np.abs(ts[None, :] - targets[:, None]).argmin(1)
        return [self.frames[i][1] for i in idx]


def preprocess(frames: list[np.ndarray], size: int = 224, box=None) -> torch.Tensor:
    if box is None:
        box = centre_box(*frames[0].shape[:2])
    mean = np.array(IMAGENET_MEAN, np.float32)
    std = np.array(IMAGENET_STD, np.float32)
    out = [(cv2.cvtColor(crop_resize(f, box, size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
           for f in frames]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)  # (T, 3, H, W)


def motion_energy(frames: list[np.ndarray]) -> float:
    g = [cv2.cvtColor(cv2.resize(f, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1])]))


class Recogniser:
    def __init__(self, model: torch.nn.Module, classes: list[str], cfg: RecogniserConfig | None = None,
                 device: str | None = None, box_fn=None) -> None:
        self.cfg = cfg or RecogniserConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.classes = [c.split("/")[-1] for c in classes]
        self.buf = FrameBuffer(self.cfg.window_s)
        self.box_fn = box_fn  # optional: MediaPipe signer box, same as training
        self._last_pred_t = -1e9
        self._recent: deque = deque(maxlen=self.cfg.stable_k)
        self._last_word: str | None = None

    def reset(self) -> None:
        self.buf.frames.clear()
        self._recent.clear()
        self._last_word = None

    @torch.no_grad()
    def predict_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        box = self.box_fn(frames) if self.box_fn else None
        clip = preprocess(frames, self.cfg.size, box).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = self.model(clip)
        return logits.float().softmax(-1)[0].cpu().numpy()

    def push(self, frame_bgr: np.ndarray, t: float | None = None) -> dict | None:
        """Add one frame. Returns a result dict when a prediction was made, else None."""
        t = time.monotonic() if t is None else t
        self.buf.add(t, frame_bgr)
        c = self.cfg
        if self.buf.span < c.min_span_s or t - self._last_pred_t < c.predict_every_s:
            return None
        self._last_pred_t = t
        frames = self.buf.sample(c.n_frames)
        energy = motion_energy(frames)
        if energy < c.motion_thresh:
            self._recent.clear()
            return {"t": t, "status": "idle", "motion": energy, "top": [], "word": None}
        probs = self.predict_frames(frames)
        order = np.argsort(-probs)[:3]
        top = [(self.classes[i], float(probs[i])) for i in order]
        self._recent.append(top[0][0] if top[0][1] >= c.min_prob else None)
        word = None
        if (len(self._recent) == c.stable_k and self._recent[0] is not None
                and len(set(self._recent)) == 1 and self._recent[0] != self._last_word):
            word = self._last_word = self._recent[0]
        return {"t": t, "status": "sign", "motion": energy, "top": top, "word": word}
