"""Average one or more skeleton models, score them and export them for the website (web/).

    python -m islvit.export_web --runs runs/e4_s42 runs/e4_s7 --manifest data/include50.csv \
        --keypoints runs/keypoints16.npz --outside data/outside.csv --outside-keypoints runs/outside16.npz --out web/model

Writes model.onnx and meta.json (words, confidence temperature, accuracy table).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .models.pose import FEAT_DIM, features, load_pose, prefix, trim
from .train_pose import load_split

SOURCES = {"isl_connect": "Real-world videos (3 Deaf signers it never saw, {w} words)",
           "bridgeconn": "Outside dictionary videos (a signer it never saw, {w} words)",
           "webcam_a": "Outside home videos (3 people it never saw, {w} words)"}


class Average(torch.nn.Module):
    def __init__(self, models: list[torch.nn.Module]) -> None:
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.log_softmax(m(x), -1) for m in self.models]).mean(0)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature that makes the shown confidence match how often the model is right (validation videos)."""
    temps = np.linspace(0.3, 3.0, 55)
    logp = [z - np.logaddexp.reduce(z, axis=1, keepdims=True) for z in (logits / t for t in temps)]
    return float(temps[np.argmin([-p[np.arange(len(y)), y].mean() for p in logp])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--outside", required=True)
    ap.add_argument("--outside-keypoints", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [load_pose(Path(r) / "best.pt") for r in a.runs]
    meta = loaded[0][1]
    assert all(m == meta for _, m in loaded), "the runs use different words or frame counts"
    model = Average([m for m, _ in loaded]).eval()

    @torch.no_grad()
    def predict(kps, frac: float = 1.0) -> np.ndarray:
        return model(torch.from_numpy(np.stack([features(prefix(trim(k), frac)) for k in kps]))).numpy()

    def score(kps, y, frac: float = 1.0) -> str:
        ok = predict(kps, frac).argmax(1) == y
        return f"{ok.mean():.1%} ({ok.sum()} of {len(y)})"

    data = load_split(a.manifest, a.keypoints)
    kps, y = data["test"][:2]
    rows = [["INCLUDE lab test videos (50 words)", score(kps, y)]]
    rows += [[f"Same videos, first {f:.0%} of the sign only", score(kps, y, f)] for f in (0.75, 0.5)]
    z = np.load(a.outside_keypoints)
    pos = {v: i for i, v in enumerate(z["video_ids"])}
    o = pd.read_csv(a.outside)
    for src, g in o[o.split == "test"].groupby("source"):
        rows.append([SOURCES.get(src, src).format(w=g.label_idx.nunique()),
                     score(z["kps"][[pos[v] for v in g.video_id]].astype(np.float32), g.label_idx.to_numpy())])

    x = torch.randn(1, meta["n_frames"], FEAT_DIM)
    torch.onnx.export(model, (x,), str(out / "model.onnx"), input_names=["x"], output_names=["logits"],
                      opset_version=18, external_data=False)
    import onnxruntime as ort
    got = ort.InferenceSession(str(out / "model.onnx")).run(None, {"x": x.numpy()})[0]
    assert np.allclose(got, model(x).detach().numpy(), atol=1e-3), "ONNX and PyTorch disagree"
    info = {"classes": [c.split("/")[-1] for c in meta["classes"]],
            "temperature": fit_temperature(predict(data["val"][0]), data["val"][1]), "scores": rows}
    (out / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[web] {out}: {(out / 'model.onnx').stat().st_size / 1e6:.1f} MB, temperature {info['temperature']:.2f}")
    for r in rows:
        print("[web]", *r, sep=" | ")


if __name__ == "__main__":
    main()
