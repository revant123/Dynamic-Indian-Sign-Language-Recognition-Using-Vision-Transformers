"""End-to-end video classifier = frame backbone + temporal head.

Used for real-time inference and to verify that the two trained stages,
glued together, reproduce the feature-based test accuracy.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .backbones import build_frame_model, embed
from .temporal import build_head


class VideoClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, clip: torch.Tensor, return_attn: bool = False):
        b, t = clip.shape[:2]
        f = embed(self.backbone, clip.flatten(0, 1)).view(b, t, -1)
        return self.head(f, return_attn=return_attn)

    @classmethod
    def from_checkpoints(cls, frame_ckpt: str | Path, temporal_ckpt: str | Path,
                         map_location: str = "cpu") -> tuple["VideoClassifier", dict]:
        fc = torch.load(frame_ckpt, map_location=map_location, weights_only=False)
        tc = torch.load(temporal_ckpt, map_location=map_location, weights_only=False)
        fa, ta = fc["args"], tc["args"]
        backbone = build_frame_model(fa["model"], fc["num_classes"], pretrained=False)
        backbone.load_state_dict(fc["model"])
        head = build_head(ta["head"], tc["dim"], tc["num_classes"], dropout=ta.get("dropout", 0.2))
        head.load_state_dict(tc["model"])
        meta = {"classes": tc.get("classes") or fc.get("classes"), "n_frames": ta.get("frames", 16),
                "backbone": fa["model"]}
        return cls(backbone, head).eval(), meta
