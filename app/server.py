"""FastAPI server for live ISL -> text.

    ISLVIT_FRAME_CKPT=runs/deit_s/best.pt \
    ISLVIT_TEMPORAL_CKPT=runs/deit_s/temporal_tf/best.pt \
    uvicorn app.server:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000. The browser sends JPEG frames with their
capture timestamps over a WebSocket; the server buffers ~2.5 s, samples 16
frames by time and streams predictions back.

Protocol (client -> server): JSON {"t": <ms since epoch>, "image": "<base64 jpeg>"}
                             or   {"cmd": "reset"}
Protocol (server -> client): JSON {"status", "top": [[word, prob], ...], "word", "latency_ms"}
"""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from islvit.models.video import VideoClassifier
from islvit.realtime import Recogniser, RecogniserConfig

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="ISL-ViT live recogniser")
_state: dict = {}


def load_model():
    if "model" not in _state:
        fc, tc = os.environ.get("ISLVIT_FRAME_CKPT"), os.environ.get("ISLVIT_TEMPORAL_CKPT")
        if not fc or not tc:
            raise RuntimeError("set ISLVIT_FRAME_CKPT and ISLVIT_TEMPORAL_CKPT")
        model, meta = VideoClassifier.from_checkpoints(fc, tc)
        _state.update(model=model, meta=meta)
    return _state["model"], _state["meta"]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    _, meta = load_model()
    return {"ok": True, "backbone": meta["backbone"], "classes": len(meta["classes"]),
            "frames": meta["n_frames"]}


@app.get("/classes")
def classes():
    _, meta = load_model()
    return [c.split("/")[-1] for c in meta["classes"]]


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    model, meta = load_model()
    rec = Recogniser(model, meta["classes"], RecogniserConfig(n_frames=meta["n_frames"]))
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
