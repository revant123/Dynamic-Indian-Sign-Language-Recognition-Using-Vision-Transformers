"""Semi-automatic signer labelling for the unseen-signer test.

INCLUDE's released metadata has no signer ID column, so a signer-independent
split needs signer labels first. With only 7 signers this is a small job:

  1. ``propose``: embed one middle frame per video with an ImageNet backbone
     (face crop when MediaPipe finds one, otherwise the whole signer crop),
     cluster into k groups, and write a CSV plus one contact sheet per cluster.
  2. A human checks the contact sheets and fixes any wrong rows in the CSV.
  3. ``apply``: copy the verified signer IDs into the manifest.

The clustering is only a labelling aid; the paper should state that signer IDs
were manually verified. (MS-ASL derived signer IDs from face embeddings in a
similar way.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def _face_crop(img_bgr: np.ndarray, detector) -> np.ndarray | None:
    if detector is None:
        return None
    res = detector.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    h, w = img_bgr.shape[:2]
    b = res.detections[0].location_data.relative_bounding_box
    x0, y0 = max(0, int((b.xmin - 0.2 * b.width) * w)), max(0, int((b.ymin - 0.3 * b.height) * h))
    x1, y1 = min(w, int((b.xmin + 1.2 * b.width) * w)), min(h, int((b.ymin + 1.2 * b.height) * h))
    return img_bgr[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None


@torch.no_grad()
def propose(manifest: str, frames_dir: str, out_dir: str, k: int = 7,
            backbone: str = "resnet50", pretrained: bool = True) -> None:
    import timm
    from sklearn.cluster import AgglomerativeClustering

    df = pd.read_csv(manifest)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import mediapipe as mp
        detector = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    except Exception:
        detector = None
        print("[signers] MediaPipe unavailable; clustering whole signer crops")

    model = timm.create_model(backbone, pretrained=pretrained, num_classes=0).eval()
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)

    feats, thumbs, used_face = [], [], []
    for r in df.itertuples():
        frames = sorted((Path(frames_dir) / "frames" / r.video_id).glob("*.jpg"))
        img = cv2.imread(str(frames[len(frames) // 2]))
        face = _face_crop(img, detector)
        x = face if face is not None else img
        used_face.append(face is not None)
        t = torch.from_numpy(cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), (224, 224))).permute(2, 0, 1)
        t = (t.float().unsqueeze(0) / 255 - mean) / std
        f = model(t)[0]
        feats.append((f / f.norm()).numpy())
        thumbs.append(cv2.resize(img, (96, 96)))

    labels = AgglomerativeClustering(n_clusters=k, linkage="average", metric="cosine").fit_predict(np.stack(feats))
    prop = pd.DataFrame({"video_id": df.video_id, "rel_path": df.rel_path, "cluster": labels,
                         "signer": labels, "face_found": used_face})
    prop.to_csv(out / "signers_proposed.csv", index=False)

    for c in range(k):
        ims = [thumbs[i] for i in np.where(labels == c)[0]]
        cols = 12
        rows = int(np.ceil(len(ims) / cols))
        sheet = np.zeros((rows * 96, cols * 96, 3), np.uint8)
        for j, im in enumerate(ims):
            sheet[(j // cols) * 96:(j // cols + 1) * 96, (j % cols) * 96:(j % cols + 1) * 96] = im
        cv2.imwrite(str(out / f"cluster_{c}.jpg"), sheet)
    print(f"[signers] cluster sizes: {np.bincount(labels).tolist()}. Check {out}/cluster_*.jpg, "
          f"fix the 'signer' column in signers_proposed.csv, then run `apply`.")


def apply(manifest: str, verified_csv: str, out: str) -> None:
    df = pd.read_csv(manifest)
    ver = pd.read_csv(verified_csv)[["video_id", "signer"]]
    df = df.drop(columns=["signer"]).merge(ver, on="video_id", how="left")
    df["signer"] = df["signer"].fillna(-1).astype(int)
    df.to_csv(out, index=False)
    print(f"[signers] wrote {out}; videos per signer: {df.signer.value_counts().sort_index().to_dict()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--manifest", required=True)
    p.add_argument("--frames-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=7)
    q = sub.add_parser("apply")
    q.add_argument("--manifest", required=True)
    q.add_argument("--verified", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "propose":
        propose(a.manifest, a.frames_dir, a.out, a.k)
    else:
        apply(a.manifest, a.verified, a.out)


if __name__ == "__main__":
    main()
