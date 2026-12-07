"""Temporal heads: turn T frame embeddings (B, T, D) into a word prediction.

* ``mean``        - average the frame embeddings (order-blind baseline).
* ``gru``         - bidirectional GRU (recurrent baseline, as in INCLUDE's LSTM models).
* ``transformer`` - our head: CLS token + learned positional embedding +
                    a 2-layer pre-norm transformer encoder over frames.

The transformer head is written out explicitly (rather than with
nn.TransformerEncoder) so it can return per-layer attention weights, which
we use to show *which frames* the model relies on.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MeanPoolHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        out = self.fc(self.drop(self.norm(x.mean(1))))
        return (out, None) if return_attn else out


class GRUHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        _, h = self.gru(self.norm(x))
        out = self.fc(self.drop(torch.cat([h[0], h[1]], dim=-1)))
        return (out, None) if return_attn else out


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor):
        h = self.n1(x)
        a, w = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x, w  # w: (B, T+1, T+1)


class TemporalTransformerHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, max_len: int = 32, depth: int = 2,
                 heads: int = 6, mlp_ratio: float = 2.0, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([_Block(dim, heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        b, t, _ = x.shape
        x = torch.cat([self.cls.expand(b, -1, -1), self.in_norm(x)], dim=1) + self.pos[:, : t + 1]
        x = self.drop(x)
        attns = []
        for blk in self.blocks:
            x, w = blk(x)
            attns.append(w)
        out = self.fc(self.norm(x[:, 0]))
        if return_attn:
            # Attention of the CLS token to each frame in the last layer: (B, T)
            return out, attns[-1][:, 0, 1:]
        return out


def build_head(kind: str, dim: int, num_classes: int, **kw) -> nn.Module:
    if kind == "mean":
        return MeanPoolHead(dim, num_classes, kw.get("dropout", 0.2))
    if kind == "gru":
        return GRUHead(dim, num_classes, dropout=kw.get("dropout", 0.2))
    if kind == "transformer":
        heads = kw.get("heads") or (6 if dim % 6 == 0 else 4 if dim % 4 == 0 else 1)
        return TemporalTransformerHead(dim, num_classes, max_len=kw.get("max_len", 32),
                                       depth=kw.get("depth", 2), heads=heads,
                                       dropout=kw.get("dropout", 0.2))
    raise ValueError(f"unknown head {kind}")
