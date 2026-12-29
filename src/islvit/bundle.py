"""Pack the trained models into one file for the demo, and read it back.

    python -m islvit.bundle --runs /kaggle/working/runs --out /kaggle/working/islvit_model.zip

The zip holds whichever of these exist:
    pose.pt          skeleton stream            (runs/pose_tf/best.pt)
    frame.pt         DeiT-Small frame model     (runs/deit_s/best.pt)
    temporal.pt      ViT temporal head          (runs/deit_s/temporal_tf/best.pt)
    fusion.json      fusion weight + accuracies (runs/fusion/results.json)
    model_info.json  classes, accuracies, what is inside
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import torch

PARTS = {
    "pose.pt": "pose_tf/best.pt",
    "frame.pt": "deit_s/best.pt",
    "temporal.pt": "deit_s/temporal_tf/best.pt",
    "fusion.json": "fusion/results.json",
}


def _slim(src: Path, dst_zip: zipfile.ZipFile, name: str) -> None:
    """Store only what inference needs (drops optimizer state, history)."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    keep = {k: ck[k] for k in ("model", "args", "num_classes", "classes", "dim", "frames", "feat_dim") if k in ck}
    tmp = src.with_suffix(".slim.tmp")
    torch.save(keep, tmp)
    dst_zip.write(tmp, name)
    tmp.unlink()


def make(runs: str, out: str) -> dict:
    runs_p = Path(runs)
    info = {"contains": [], "test_top1": {}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, rel in PARTS.items():
            src = runs_p / rel
            if not src.exists():
                continue
            if name.endswith(".pt"):
                _slim(src, z, name)
                ck = torch.load(src, map_location="cpu", weights_only=False)
                info.setdefault("classes", ck.get("classes"))
            else:
                z.write(src, name)
            info["contains"].append(name)
            res = src.parent / "results.json"
            if res.exists():
                r = json.loads(res.read_text())
                t = r.get("test", {})
                top1 = t.get("top1", t.get("video_meanpool", {}).get("top1"))
                if top1 is not None:
                    info["test_top1"][name.split(".")[0]] = round(float(top1), 4)
        if not info["contains"]:
            raise SystemExit(f"no trained models found under {runs}")
        info["streams"] = [s for s, need in (("pose", {"pose.pt"}), ("vit", {"frame.pt", "temporal.pt"}))
                           if need <= set(info["contains"])]
        z.writestr("model_info.json", json.dumps(info, indent=2))
    print(f"[bundle] wrote {out}: {info['contains']} | test top-1 {info['test_top1']}")
    return info


def unpack(path: str, dest: str | None = None) -> Path:
    """Accept a .zip or an already-unpacked folder; return the folder."""
    p = Path(path).expanduser()
    if p.is_dir():
        return p
    if not p.exists():
        raise SystemExit(f"model file not found: {p}")
    d = Path(dest).expanduser() if dest else Path.home() / ".cache" / "islvit" / p.stem
    d.mkdir(parents=True, exist_ok=True)
    for name in [*PARTS, "model_info.json"]:   # never mix files from an older model with this one
        (d / name).unlink(missing_ok=True)
    with zipfile.ZipFile(p) as z:
        z.extractall(d)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    make(a.runs, a.out)


if __name__ == "__main__":
    main()
