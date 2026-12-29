"""End-to-end smoke tests on synthetic videos (CPU, no downloads, ~1-2 min)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import synthetic  # noqa: E402

from islvit.data import datasets as D  # noqa: E402
from islvit.data import metadata as M  # noqa: E402
from islvit.data.extract_frames import sample_indices  # noqa: E402


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("isl")
    paths = synthetic.build(root)
    df = M.from_local(paths["video_root"], paths["train_csv"], paths["test_csv"])
    df = M.carve_validation(df, 0.15, seed=0)
    manifest = root / "manifest.csv"
    df.to_csv(manifest, index=False)
    frames = root / "frames16"
    subprocess.run([sys.executable, "-m", "islvit.data.extract_frames", "--manifest", str(manifest),
                    "--video-root", str(paths["video_root"]), "--out", str(frames), "--no-crop",
                    "--workers", "1"], check=True)
    return {"root": root, "manifest": manifest, "frames": frames, "df": df}


def test_manifest_is_video_level(ws):
    df = ws["df"]
    assert set(df.split) == {"train", "val", "test"}
    assert df.label_idx.nunique() == 4
    assert df.groupby("video_id").split.nunique().max() == 1
    assert df.groupby("label_idx").apply(lambda g: (g.split == "val").sum()).min() >= 1


def test_label_cleaning_and_keys():
    assert M.clean_label("50. Yellow") == "Yellow"
    assert M.norm_key("./Colours/50. Yellow/MVI_5194.MOV") == "yellow/mvi_5194.mov"
    assert M.norm_key("Other/50. Yellow/MVI_5194.MOV") == M.norm_key("Colours/Yellow/mvi_5194.mov")


def test_sampling_spans_clip():
    idx = sample_indices(63, 16)
    assert len(idx) == 16 and idx[0] <= 3 and idx[-1] >= 59 and np.all(np.diff(idx) >= 0)
    assert len(sample_indices(5, 16)) == 16  # short clips repeat frames


def test_extraction_output(ws):
    log = pd.read_csv(ws["frames"] / "extract_log.csv")
    assert log.ok.all()
    v = ws["df"].video_id.iloc[0]
    assert len(list((ws["frames"] / "frames" / v).glob("*.jpg"))) == 16


def test_clip_augmentation_consistent_and_no_flip(ws):
    ds = D.ClipDataset(ws["df"], ws["frames"], ["train"], transform=D.build_transform(True))
    clip, y, _ = ds[0]
    assert clip.shape == (16, 3, 224, 224)
    names = [type(t).__name__ for t in D.build_transform(True).transforms]
    assert not any("Flip" in n for n in names)


def test_random_frame_split_leaks_and_video_split_does_not(ws):
    tr, te = D.random_frame_split(ws["df"], 16, 0.2, 0)
    assert D.video_overlap(tr, te) > 0.9
    a = D.FrameDataset.from_manifest(ws["df"], ws["frames"], ["train"]).items
    b = D.FrameDataset.from_manifest(ws["df"], ws["frames"], ["test"]).items
    assert D.video_overlap(a, b) == 0.0


def test_temporal_head_shapes_and_attention():
    from islvit.models.temporal import build_head
    x = torch.randn(3, 16, 384)
    for kind in ("mean", "gru", "transformer"):
        h = build_head(kind, 384, 5).eval()   # attention maps are read in eval mode (no dropout)
        out, att = h(x, return_attn=True)
        assert out.shape == (3, 5)
        if kind == "transformer":
            assert att.shape == (3, 16)
            # CLS-to-frame weights: non-negative, and sum to <= 1 (the rest is CLS attending to itself)
            assert bool((att >= 0).all()) and bool((att.sum(-1) <= 1.0 + 1e-5).all())


def test_full_two_stage_pipeline(ws, tmp_path):
    from islvit import collect_results, extract_features, train_frame, train_temporal

    common = ["--manifest", str(ws["manifest"]), "--frames-dir", str(ws["frames"])]
    run = tmp_path / "runs" / "cnn"
    res = train_frame.main(common + ["--out", str(run), "--model", "signspeak_cnn", "--epochs", "3",
                                     "--bs", "32", "--lr", "1e-3", "--head-lr-mult", "1", "--workers", "0"])
    assert 0.0 <= res["test"]["video_meanpool"]["top1"] <= 1.0
    # Resume: re-running the finished run must not crash and must not retrain.
    train_frame.main(common + ["--out", str(run), "--model", "signspeak_cnn", "--epochs", "3",
                               "--workers", "0"])

    feats = run / "features.pt"
    extract_features.main(["--ckpt", str(run / "best.pt"), *common, "--out", str(feats),
                           "--aug-views", "1", "--workers", "0"])
    data = torch.load(feats, weights_only=False)
    assert data["train"]["feats"].shape[1:] == (16, 256)
    assert data["train"]["aug_feats"].shape[0] == 1

    tf = train_temporal.main(["--features", str(feats), "--out", str(run / "tf"), "--head", "transformer",
                              "--epochs", "60", "--patience", "60"])
    mp = train_temporal.main(["--features", str(feats), "--out", str(run / "mean"), "--head", "mean",
                              "--epochs", "60", "--patience", "60"])
    t8 = train_temporal.main(["--features", str(feats), "--out", str(run / "tf8"), "--head", "transformer",
                              "--frames", "8", "--epochs", "5"])
    assert t8["frames"] == 8
    for r in ("tf", "mean"):
        assert (run / r / "confusion.png").exists()
    print(f"synthetic: transformer {tf['test']['top1']:.2f} vs mean-pool {mp['test']['top1']:.2f}")

    table = collect_results.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "results")])
    assert len(table) == 4 and (tmp_path / "results" / "results_table.tex").exists()


def test_leakage_mode_runs(ws, tmp_path):
    from islvit import train_frame
    res = train_frame.main(["--manifest", str(ws["manifest"]), "--frames-dir", str(ws["frames"]),
                            "--out", str(tmp_path / "leaky"), "--model", "signspeak_cnn", "--split",
                            "random_frame", "--epochs", "1", "--workers", "0"])
    assert res["split"] == "random_frame"


def test_deit_path_explain_and_realtime(ws, tmp_path):
    """DeiT-Tiny (random init: no downloads here) through both stages, rollout and the live recogniser."""
    from islvit import explain, extract_features, train_frame, train_temporal
    from islvit.models.video import VideoClassifier
    from islvit.realtime import Recogniser, RecogniserConfig

    common = ["--manifest", str(ws["manifest"]), "--frames-dir", str(ws["frames"])]
    run = tmp_path / "deit"
    train_frame.main(common + ["--out", str(run), "--model", "deit_tiny_patch16_224", "--no-pretrained",
                               "--epochs", "1", "--bs", "16", "--max-steps", "2", "--workers", "0"])
    extract_features.main(["--ckpt", str(run / "best.pt"), *common, "--out", str(run / "f.pt"),
                           "--aug-views", "0", "--workers", "0"])
    train_temporal.main(["--features", str(run / "f.pt"), "--out", str(run / "tf"), "--epochs", "3"])
    explain.main(["--frame-ckpt", str(run / "best.pt"), "--temporal-ckpt", str(run / "tf" / "best.pt"),
                  *common, "--out", str(run / "explain"), "--n", "1"])
    assert list((run / "explain").glob("*.png"))

    model, meta = VideoClassifier.from_checkpoints(run / "best.pt", run / "tf" / "best.pt")
    rec = Recogniser(model, meta["classes"], RecogniserConfig(motion_thresh=0.0, stable_k=1, min_prob=0.0),
                     device="cpu")
    rng = np.random.default_rng(0)
    outs = []
    for i in range(30):  # 3 s of 10 fps frames with a moving square
        img = np.full((240, 320, 3), 60, np.uint8)
        x = 40 + 8 * i
        img[100:140, x:x + 40] = (60, 200, 230)
        r = rec.push(img + rng.integers(0, 3, img.shape, dtype=np.uint8), t=i * 0.1)
        if r:
            outs.append(r)
    assert outs and outs[0]["t"] >= 1.5 - 1e-9          # waits for >= min_span_s of frames
    assert all(len(o["top"]) == 3 for o in outs)
    # Buffer covers ~window_s of time, not the last 16 frames.
    assert 2.3 <= rec.buf.span <= 2.5 + 1e-9

    # Server: health + one websocket round-trip.
    import base64
    import os

    import cv2
    os.environ["ISLVIT_FRAME_CKPT"] = str(run / "best.pt")
    os.environ["ISLVIT_TEMPORAL_CKPT"] = str(run / "tf" / "best.pt")
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from fastapi.testclient import TestClient
    import app.server as server
    server._state.clear()
    client = TestClient(server.app)
    assert client.get("/health").json()["ok"]
    with client.websocket_connect("/ws") as w:
        got = None
        for i in range(25):
            img = np.full((240, 320, 3), 60, np.uint8)
            img[100:140, 20 + 10 * i:60 + 10 * i] = 230
            b64 = base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()
            w.send_json({"t": i * 100, "image": b64})
            if i == 24:
                got = w.receive_json()
        assert got["status"] in {"sign", "idle"}


def test_pose_crop_path_runs(ws, tmp_path):
    """Extraction WITH the pose crop: must work with whichever MediaPipe API is installed
    (or fall back to a centre crop), never crash. Synthetic clips have no person -> 'centre'."""
    pytest.importorskip("mediapipe")
    out = tmp_path / "crop"
    one = ws["df"].head(2)
    m = tmp_path / "m.csv"
    one.to_csv(m, index=False)
    subprocess.run([sys.executable, "-m", "islvit.data.extract_frames", "--manifest", str(m),
                    "--video-root", str(ws["root"] / "videos"), "--out", str(out), "--workers", "2"], check=True)
    log = pd.read_csv(out / "extract_log.csv")
    assert log.ok.all() and set(log.crop) <= {"pose", "centre"}
