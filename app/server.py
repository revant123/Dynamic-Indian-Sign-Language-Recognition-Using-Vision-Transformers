"""FastAPI server for live ISL -> text.

Set the checkpoints you have, then start the server:

    ISLVIT_FRAME_CKPT=runs/deit_s/best.pt \\
    ISLVIT_TEMPORAL_CKPT=runs/deit_s/temporal_tf/best.pt \\
    ISLVIT_POSE_CKPT=runs/pose_tf/best.pt \\
    ISLVIT_FUSION=runs/fusion/results.json \\
    uvicorn app.server:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000.

* ViT checkpoints only    -> appearance stream.
* Pose checkpoint only    -> skeleton stream (fast on a laptop CPU).
* Both                    -> fused, with the validation-tuned weight from
                             ISLVIT_FUSION (or ISLVIT_WEIGHT_VIT, default 0.5).
ISLVIT_MODE=vit|pose|fusion forces one.

Protocol (client -> server): JSON {"t": <ms>, "image": "<base64 jpeg>"} or {"cmd": "reset"}
Protocol (server -> client): JSON {"status", "top": [[word, prob], ...], "word", "mode", "latency_ms"}
"""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from islvit.realtime import Recogniser, RecogniserConfig

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="ISL live recogniser")
_state: dict = {}


def load_models() -> dict:
    if _state:
        return _state
    env = os.environ
    mode = env.get("ISLVIT_MODE")
    vit = pose = None
    classes = None
    n_frames = 16
    if env.get("ISLVIT_FRAME_CKPT") and env.get("ISLVIT_TEMPORAL_CKPT") and mode != "pose":
        from islvit.models.video import VideoClassifier
        vit, meta = VideoClassifier.from_checkpoints(env["ISLVIT_FRAME_CKPT"], env["ISLVIT_TEMPORAL_CKPT"])
        classes, n_frames = meta["classes"], meta["n_frames"]
    if env.get("ISLVIT_POSE_CKPT") and mode != "vit":
        from islvit.models.pose import load_pose
        pose, pmeta = load_pose(env["ISLVIT_POSE_CKPT"])
        if classes is not None and pmeta["classes"] != classes:
            raise RuntimeError("ViT and pose checkpoints were trained on different class lists")
        classes = classes or pmeta["classes"]
        n_frames = pmeta["n_frames"] if vit is None else n_frames
    if vit is None and pose is None:
        raise RuntimeError("set ISLVIT_FRAME_CKPT + ISLVIT_TEMPORAL_CKPT and/or ISLVIT_POSE_CKPT")
    w = float(env.get("ISLVIT_WEIGHT_VIT", 0.5))
    if env.get("ISLVIT_FUSION") and Path(env["ISLVIT_FUSION"]).exists():
        w = float(json.loads(Path(env["ISLVIT_FUSION"]).read_text())["weight_a"])
    _state.update(vit=vit, pose=pose, classes=classes, n_frames=n_frames, weight_vit=w)
    return _state


def make_recogniser() -> Recogniser:
    s = load_models()
    return Recogniser(s["vit"], s["classes"], RecogniserConfig(n_frames=s["n_frames"]),
                      pose_model=s["pose"], weight_vit=s["weight_vit"])


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    s = load_models()
    mode = "fusion" if s["vit"] is not None and s["pose"] is not None else ("vit" if s["vit"] is not None else "pose")
    return {"ok": True, "mode": mode, "classes": len(s["classes"]), "frames": s["n_frames"],
            "weight_vit": s["weight_vit"] if mode == "fusion" else None}


@app.get("/classes")
def classes():
    return [c.split("/")[-1] for c in load_models()["classes"]]


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    rec = make_recogniser()
    try:
        while True:
            msg = await socket.receive_json()
            if msg.get("cmd") == "reset":
                rec.reset()
                continue
            raw = base64.b64decode(msg["image"].split(",")[-1])
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            t0 = time.perf_counter()
            res = rec.push(frame, t=msg.get("t", time.time() * 1000) / 1000.0)
            if res is not None:
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                await socket.send_json(res)
    except WebSocketDisconnect:
        pass
