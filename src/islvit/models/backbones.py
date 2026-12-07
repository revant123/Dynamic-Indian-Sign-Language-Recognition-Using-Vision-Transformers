"""Frame-level backbones.

* ``deit_small_patch16_224`` - main model (22M params, 384-d CLS embedding).
* ``deit_tiny_patch16_224``  - real-time fallback (5.7M params, 192-d).
* ``resnet18``               - ImageNet CNN baseline (512-d).
* ``signspeak_cnn``          - re-implementation of the earlier SignSpeak-style
                               2-conv-layer CNN at 64x64, the historical baseline.

All expose ``embed(model, x) -> (B, D)`` so the temporal stage does not care
which backbone produced the features.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignSpeakCNN(nn.Module):
    """Small CNN in the spirit of the earlier SignSpeak prototype (64x64 input)."""

    def __init__(self, num_classes: int, in_size: int = 64) -> None:
        super().__init__()
        self.in_size = in_size
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(64 * 16, 256), nn.ReLU(), nn.Dropout(0.3),
        )
        self.num_features = 256
        self.head = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.in_size, self.in_size), mode="bilinear", align_corners=False)
        return self.features(x)

    def forward_head(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        return x if pre_logits else self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def build_frame_model(name: str, num_classes: int, pretrained: bool = True,
                      drop_path: float = 0.1) -> nn.Module:
    if name == "signspeak_cnn":
        return SignSpeakCNN(num_classes)
    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if name.startswith(("deit", "vit")):
        kwargs["drop_path_rate"] = drop_path
    return timm.create_model(name, **kwargs)


def embed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled pre-logit embedding: the CLS token for DeiT, global-pooled features for CNNs."""
    return model.forward_head(model.forward_features(x), pre_logits=True)


def freeze_blocks(model: nn.Module, n: int) -> None:
    """Freeze patch embedding + the first n transformer blocks (overfitting fallback)."""
    if n <= 0 or not hasattr(model, "blocks"):
        return
    for p in model.patch_embed.parameters():
        p.requires_grad = False
    for attr in ("cls_token", "pos_embed", "dist_token"):
        t = getattr(model, attr, None)
        if isinstance(t, nn.Parameter):
            t.requires_grad = False
    for blk in model.blocks[:n]:
        for p in blk.parameters():
            p.requires_grad = False


def param_groups(model: nn.Module, lr: float, head_lr_mult: float, wd: float) -> list[dict]:
    """Higher LR for the new classifier head; no weight decay on norms/biases/tokens."""
    head_names = {"head", "fc", "classifier", "head_dist"}
    groups = {k: [] for k in ("b_decay", "b_nodecay", "h_decay", "h_nodecay")}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n.split(".")[0] in head_names
        no_decay = p.ndim <= 1 or n.endswith(".bias") or "token" in n or "pos_embed" in n
        groups[("h_" if is_head else "b_") + ("nodecay" if no_decay else "decay")].append(p)
    out = [
        {"params": groups["b_decay"], "lr": lr, "weight_decay": wd},
        {"params": groups["b_nodecay"], "lr": lr, "weight_decay": 0.0},
        {"params": groups["h_decay"], "lr": lr * head_lr_mult, "weight_decay": wd},
        {"params": groups["h_nodecay"], "lr": lr * head_lr_mult, "weight_decay": 0.0},
    ]
    return [g for g in out if g["params"]]
