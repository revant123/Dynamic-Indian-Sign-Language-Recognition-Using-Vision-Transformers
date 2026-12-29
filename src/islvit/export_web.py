"""Export the word, letter and number models for the website (web/).

    python -m islvit.export_web --words runs/words --letters runs/letters --numbers runs/numbers --out web/model

Writes words.onnx, letters.onnx, numbers.onnx and meta.json (names, confidence rules, accuracy table).
--scores is a JSON list of [test, result] rows for the site's accuracy table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .models.hands import HAND_FEAT, hand_net
from .models.pose import FEAT_DIM, PoseClassifier


def export(model: torch.nn.Module, x: torch.Tensor, path: Path) -> None:
    import onnx
    import onnxruntime as ort
    torch.onnx.export(model, (x,), str(path), input_names=["x"], output_names=["logits"], opset_version=18, external_data=False)
    m = onnx.load(path)
    for part in (m, m.graph, *m.graph.node, *m.graph.value_info, *m.graph.initializer, *m.functions, *(n for f in m.functions for n in f.node)):
        del part.metadata_props[:]                 # debug text that holds local folder names
    onnx.save(m, path)
    got = ort.InferenceSession(str(path)).run(None, {"x": x.numpy()})[0]
    assert np.allclose(got, model(x).detach().numpy(), atol=1e-3), f"{path.name}: ONNX and PyTorch disagree"
    print(f"[web] {path.name}: {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", required=True)
    ap.add_argument("--letters", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--scores")
    ap.add_argument("--temperature", type=float, default=1.0, help="tuned on validation signers")
    ap.add_argument("--ok", type=float, default=0.5, help="lowest confidence that counts as an answer")
    ap.add_argument("--sure", type=float, default=0.7, help="confidence needed to answer before the sign ends")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(Path(a.words) / "best.pt", map_location="cpu", weights_only=False)
    model = PoseClassifier(len(ck["names"]), dim=256, depth=4, dropout=0.2, max_len=32)
    model.load_state_dict(ck["model"])
    export(model.eval(), torch.randn(1, 16, FEAT_DIM), out / "words.onnx")
    meta = {"words": {"names": ck["names"], "temperature": a.temperature, "ok": a.ok, "sure": a.sure}}
    for kind in ("letters", "numbers"):
        ck = torch.load(Path(getattr(a, kind)) / "best.pt", map_location="cpu", weights_only=False)
        net = hand_net(len(ck["names"]))
        net.load_state_dict(ck["model"])
        export(net.eval(), torch.randn(1, HAND_FEAT), out / f"{kind}.onnx")
        meta[kind] = {"names": ck["names"]}
    meta["scores"] = json.loads(Path(a.scores).read_text()) if a.scores else []
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
