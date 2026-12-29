"""Pose stream: features, training, fusion and the live recogniser in pose/fusion mode."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from islvit import fuse, train_pose
from islvit.models.pose import FEAT_DIM, PoseClassifier, augment, features, fill_gaps, load_pose

T = 16
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # right, left, down, up


def _skeleton(direction, rng, t=T, miss=0.15):
    """A seated signer: fixed body, right hand moving in `direction`, fixed handshape."""
    k = np.zeros((t, 75, 3), np.float32)
    body = {0: (0.5, 0.25), 2: (0.48, 0.23), 5: (0.52, 0.23), 9: (0.48, 0.29), 10: (0.52, 0.29),
            11: (0.4, 0.4), 12: (0.6, 0.4), 13: (0.35, 0.6), 14: (0.65, 0.6), 15: (0.38, 0.75), 16: (0.62, 0.75)}
    shape = rng.normal(0, 0.03, (21, 2)) * 0 + np.stack([np.cos(np.linspace(0, 3, 21)), np.sin(np.linspace(0, 3, 21))], 1) * 0.04
    jitter = rng.normal(0, 0.01, 2)
    for i in range(t):
        s = (i / (t - 1) - 0.5) * 0.3
        for j, (x, y) in body.items():
            k[i, j] = (x + jitter[0], y + jitter[1], 0.99)
        wrist = np.array([0.62 + direction[0] * s, 0.55 + direction[1] * s]) + jitter
        k[i, 16, :2] = wrist
        if rng.random() > miss:
            k[i, 54:75, :2] = wrist + shape + rng.normal(0, 0.003, (21, 2))
            k[i, 54:75, 2] = 1.0
    return k


def _dataset(tmp_path, n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, kps = [], []
    for c, d in enumerate(DIRS):
        for j in range(n_per):
            split = "test" if j < 8 else "val" if j < 14 else "train"
            vid = f"v{c:02d}{j:03d}"
            rows.append({"video_id": vid, "rel_path": f"x/{vid}.mov", "category": "Dir", "label": str(d),
                         "class_key": f"Dir/{c}", "label_idx": c, "split": split, "signer": -1})
            kps.append(_skeleton(d, rng))
    man = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    kp = tmp_path / "kps.npz"
    np.savez_compressed(kp, kps=np.stack(kps).astype(np.float16), video_ids=np.array([r["video_id"] for r in rows]))
    return man, kp


def test_features_shape_and_gap_filling():
    rng = np.random.default_rng(0)
    k = _skeleton((1, 0), rng, miss=0.0)
    k[5:8, 54:75] = 0                      # hand missed for 3 frames
    g = fill_gaps(k)
    assert (g[5:8, 54, 2] == 0.5).all()    # marked as filled in
    assert np.allclose(g[6, 54, :2], (k[4, 54, :2] + k[8, 54, :2]) / 2, atol=0.02)
    f = features(k)
    assert f.shape == (T, FEAT_DIM) and np.isfinite(f).all()
    # Hand-shape features are invariant to where the hand is (translation) ...
    k2 = k.copy(); k2[:, 54:75, :2] += 0.05
    assert np.allclose(features(k2)[:, -86:-2], f[:, -86:-2], atol=1e-4)
    # ... and body-frame features to where the signer stands.
    k3 = k.copy(); k3[..., :2] += np.where(k3[..., 2:3] > 0, 0.07, 0)
    assert np.allclose(features(k3), f, atol=1e-4)
    a = augment(k, rng)
    assert a.shape == k.shape and features(a).shape == f.shape
    # empty clip (nobody detected) must not crash
    assert np.isfinite(features(np.zeros((T, 75, 3), np.float32))).all()


def test_pose_model_learns_movement_and_fuses(tmp_path):
    man, kp = _dataset(tmp_path)
    r = train_pose.main(["--manifest", str(man), "--keypoints", str(kp), "--out", str(tmp_path / "pose"),
                         "--epochs", "40", "--patience", "40", "--dim", "64", "--depth", "2", "--workers", "0",
                         "--bs", "32"])
    print(f"pose stream on movement-only task: test top1 {r['test']['top1']:.2f}")
    assert r["test"]["top1"] >= 0.9
    for f in ("best.pt", "val_logits.npz", "test_logits.npz", "confusion.png"):
        assert (tmp_path / "pose" / f).exists()

    # A second, weak stream (noisy logits) fused with the strong one: fusion must not be worse than the strong one.
    weak = tmp_path / "weak"
    weak.mkdir()
    rng = np.random.default_rng(1)
    for split in ("val", "test"):
        z = np.load(tmp_path / "pose" / f"{split}_logits.npz")
        noisy = rng.normal(0, 1, z["logits"].shape)
        np.savez_compressed(weak / f"{split}_logits.npz", logits=noisy, y=z["y"], video_ids=z["video_ids"])
    res = fuse.main(["--a", str(weak), "--b", str(tmp_path / "pose"), "--out", str(tmp_path / "fusion")])
    assert res["weight_a"] <= 0.5            # learns to trust the strong stream
    assert res["test"]["top1"] >= res["test_stream_b"]["top1"] - 0.05

    model, meta = load_pose(tmp_path / "pose" / "best.pt")
    assert meta["n_frames"] == T and len(meta["classes"]) == 4


def test_keypoint_cli_on_frames(tmp_path):
    """Keypoint extraction over extracted frames (synthetic frames contain no person -> zeros, no crash)."""
    pytest.importorskip("mediapipe")
    sys.path.insert(0, str(Path(__file__).parent))
    import synthetic
    from islvit.data import metadata as M
    p = synthetic.build(tmp_path, videos_per_class=2, test_per_class=1)
    df = M.from_local(p["video_root"], p["train_csv"], p["test_csv"])
    man = tmp_path / "m.csv"
    df.to_csv(man, index=False)
    subprocess.run([sys.executable, "-m", "islvit.data.extract_frames", "--manifest", str(man), "--video-root",
                    str(p["video_root"]), "--out", str(tmp_path / "fr"), "--no-crop", "--workers", "1"], check=True)
    subprocess.run([sys.executable, "-m", "islvit.keypoints", "--manifest", str(man), "--frames-dir",
                    str(tmp_path / "fr"), "--out", str(tmp_path / "k.npz"), "--workers", "2"], check=True)
    z = np.load(tmp_path / "k.npz")
    assert z["kps"].shape == (len(df), 16, 75, 3)
    assert list(z["video_ids"]) == df.video_id.tolist()


def test_keypoint_worker_startup_failure_stops(tmp_path):
    """A worker that cannot load its model must end the run with an error, not hang."""
    pytest.importorskip("mediapipe")
    man = tmp_path / "m.csv"
    man.write_text("video_id\nv0\n")
    blocked = tmp_path / "file"          # a file where the model folder should be: loading always fails
    blocked.write_text("")
    r = subprocess.run([sys.executable, "-m", "islvit.keypoints", "--manifest", str(man), "--frames-dir", str(tmp_path),
                        "--out", str(tmp_path / "k.npz"), "--workers", "2"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "ISLVIT_MODEL_DIR": str(blocked)})
    assert r.returncode != 0 and "BrokenProcessPool" in r.stderr


def test_realtime_pose_and_fusion_modes(tmp_path):
    from islvit.realtime import Recogniser, RecogniserConfig
    classes = [f"Dir/{i}" for i in range(4)]
    pose = PoseClassifier(4, dim=32, depth=1, heads=4)

    class TinyVit(torch.nn.Module):
        def forward(self, clip):
            return clip.mean(dim=(1, 2, 3, 4)).unsqueeze(-1).repeat(1, 4)

    cfg = RecogniserConfig(motion_thresh=0.0, min_hand_frac=0.0, stable_k=1, min_prob=0.0, crop="centre")
    for vit, mode in ((None, "pose"), (TinyVit(), "fusion")):
        rec = Recogniser(vit, classes, cfg, device="cpu", pose_model=pose, weight_vit=0.3)
        assert rec.mode == mode
        outs = []
        for i in range(25):
            img = np.full((240, 320, 3), 60, np.uint8)
            img[100:140, 20 + 10 * i:60 + 10 * i] = 230
            r = rec.push(img, t=i * 0.1)
            if r:
                outs.append(r)
        assert outs and all(len(o["top"]) == 3 and o["mode"] == mode for o in outs)
        assert abs(sum(p for _, p in outs[-1]["top"]) - 1) < 1.0   # top-3 of a probability vector


def test_bundle_and_demo_configure(tmp_path):
    """train -> islvit_model.zip -> demo picks pose mode on CPU -> server answers."""
    from islvit import bundle, demo
    man, kp = _dataset(tmp_path, n_per=16)
    runs = tmp_path / "runs"
    train_pose.main(["--manifest", str(man), "--keypoints", str(kp), "--out", str(runs / "pose_tf"),
                     "--epochs", "2", "--dim", "32", "--depth", "1", "--workers", "0"])
    info = bundle.make(str(runs), str(tmp_path / "islvit_model.zip"))
    assert info["contains"] == ["pose.pt"] and info["streams"] == ["pose"]
    chosen = demo.configure(str(tmp_path / "islvit_model.zip"), "auto")
    assert chosen["mode"] == "pose"
    with pytest.raises(SystemExit):
        demo.configure(str(tmp_path / "islvit_model.zip"), "fusion")   # no ViT inside
    demo.configure(str(tmp_path / "islvit_model.zip"), "pose")
    sys.path.insert(0, str(demo.REPO_ROOT))
    import app.server as server
    server._state.clear()
    from fastapi.testclient import TestClient
    assert TestClient(server.app).get("/health").json()["mode"] == "pose"
