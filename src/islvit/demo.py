"""Run the live ISL recogniser with one command.

    python -m islvit.demo --models islvit_model.zip

Unpacks the model file, picks the fastest setup that your computer can run
in real time, starts the server and opens the webcam page in your browser.

    --mode auto    pose stream on a CPU, pose + ViT fusion when a GPU is present (default)
    --mode pose    skeleton stream only (fast, any laptop)
    --mode vit     appearance stream only
    --mode fusion  both streams (most accurate; slow without a GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

from .bundle import unpack

REPO_ROOT = Path(__file__).resolve().parents[2]   # so `app.server` imports from a source checkout


def configure(models: str, mode: str = "auto") -> dict:
    """Set the server's environment variables from a model bundle. Returns what was chosen."""
    d = unpack(models)
    info = json.loads((d / "model_info.json").read_text()) if (d / "model_info.json").exists() else {}
    has_pose = (d / "pose.pt").exists()
    has_vit = (d / "frame.pt").exists() and (d / "temporal.pt").exists()
    if mode == "auto":
        import torch
        gpu = torch.cuda.is_available()
        mode = "fusion" if (gpu and has_pose and has_vit) else "pose" if has_pose else "vit"
    need = {"pose": has_pose, "vit": has_vit, "fusion": has_pose and has_vit}
    if not need[mode]:
        raise SystemExit(f"mode '{mode}' needs models that are not in {models} (it has: {info.get('contains')})")
    for k in ("ISLVIT_FRAME_CKPT", "ISLVIT_TEMPORAL_CKPT", "ISLVIT_POSE_CKPT", "ISLVIT_FUSION", "ISLVIT_MODE"):
        os.environ.pop(k, None)
    if mode in ("vit", "fusion"):
        os.environ["ISLVIT_FRAME_CKPT"] = str(d / "frame.pt")
        os.environ["ISLVIT_TEMPORAL_CKPT"] = str(d / "temporal.pt")
    if mode in ("pose", "fusion"):
        os.environ["ISLVIT_POSE_CKPT"] = str(d / "pose.pt")
    if mode == "fusion" and (d / "fusion.json").exists():
        os.environ["ISLVIT_FUSION"] = str(d / "fusion.json")
    os.environ["ISLVIT_MODE"] = mode
    return {"mode": mode, "folder": str(d), "test_top1": info.get("test_top1", {})}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Live Indian Sign Language recogniser")
    ap.add_argument("--models", required=True, help="islvit_model.zip (or its unpacked folder)")
    ap.add_argument("--mode", choices=["auto", "pose", "vit", "fusion"], default="auto")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    chosen = configure(a.models, a.mode)
    acc = ", ".join(f"{k} {v:.1%}" for k, v in chosen["test_top1"].items())
    print(f"[demo] mode: {chosen['mode']} | models: {chosen['folder']}" + (f" | test top-1: {acc}" if acc else ""))
    sys.path.insert(0, str(REPO_ROOT))
    import uvicorn

    url = f"http://{a.host}:{a.port}"
    if not a.no_browser:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    print(f"[demo] open {url} , allow the camera, click Start. Ctrl+C to stop.")
    uvicorn.run("app.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
