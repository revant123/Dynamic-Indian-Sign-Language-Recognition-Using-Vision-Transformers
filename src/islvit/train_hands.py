"""Train the letter (A-Z) and number (0-9) models on hand points.

    python -m islvit.train_hands --kind letters --photos photos.npz --spelling fsk/ --labels fs_csv/ --everyday hmk/ --out runs/letters

Photos: npz with k (N, 75, 3) and y rows (source, sign, file). Spelling: the ISL-Fingerspelling videos as points.
Tests: signer_02 (never trained on) for letters and the photo source in --hold for both.
Every model also learns "none": hands doing everyday things, which must not be read as a sign.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .models.hands import hand_features, hand_net
from .models.pose import mirror


def spelled(points: str, labels: str):
    """Middle half of every spelled letter: points, letter, signer, letter id."""
    signer = pd.read_csv(Path(labels) / "signer_split.csv").set_index("uid").signer
    ks, ys, ss, ids, n = [], [], [], [], 0
    for uid, g in pd.read_csv(Path(labels) / "letter_annotations.csv").groupby("uid"):
        f = Path(points) / f"{uid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        k, at = z["k"].astype(np.float32), z["f"]
        for r in g.itertuples():
            c = str(r.letter).upper()
            if len(c) != 1 or not "A" <= c <= "Z":
                continue
            q = (r.end_frame - r.start_frame) / 4
            i = np.flatnonzero((at >= r.start_frame + q) & (at <= r.end_frame - q) & (k[:, [33, 54], 2] > 0).any(1))
            n += 1
            ks.append(k[i]), ys.extend([c] * len(i)), ss.extend([signer[uid]] * len(i)), ids.extend([n] * len(i))
    return np.concatenate(ks), np.array(ys), np.array(ss), np.array(ids), n


def everyday(folder: str, part: int):
    """Frames with a hand in clips where nobody is signing; clips are split in two halves (part 0 / 1)."""
    fs = sorted(glob.glob(f"{folder}/*.npz"))
    fs = fs[: len(fs) // 2] if part == 0 else fs[len(fs) // 2:]
    ks = [np.load(f)["k"].astype(np.float32) for f in fs]
    k = np.concatenate([x for x in ks if x.ndim == 3])
    return k[(k[:, [33, 54], 2] > 0).any(1)]


def jitter(k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turned, stretched, noisy and left-handed copies; sometimes one hand is lost."""
    n = len(k)
    flip = rng.random(n) < 0.3
    k = np.where(flip[:, None, None], mirror(k), k)
    a, sx = np.deg2rad(rng.normal(0, 25, n)), rng.uniform(0.75, 1.2, n)
    x, y = k[..., 0] * sx[:, None], k[..., 1]
    size = np.ptp(k[:, 33:, 1], axis=1)[:, None]
    out = k.copy()
    out[..., 0] = x * np.cos(a)[:, None] - y * np.sin(a)[:, None] + rng.normal(0, 0.012, x.shape) * size
    out[..., 1] = x * np.sin(a)[:, None] + y * np.cos(a)[:, None] + rng.normal(0, 0.012, x.shape) * size
    both = (k[:, 33, 2] > 0) & (k[:, 54, 2] > 0)
    lose = both & (rng.random(n) < 0.12)
    out[lose, 33:54] = 0
    out[k[..., 2] <= 0] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["letters", "numbers"], required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--hold", default="num_m", help="photo source kept for testing")
    ap.add_argument("--spelling")
    ap.add_argument("--labels")
    ap.add_argument("--everyday", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    signs = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ" if a.kind == "letters" else "0123456789")
    names, ix = signs + ["none"], {c: i for i, c in enumerate(signs)}
    z = np.load(a.photos)
    pk, (src, sign) = z["k"].astype(np.float32), z["y"][:, :2].T
    seen = (pk[:, [33, 54], 2] > 0).any(1)
    if a.kind == "numbers":            # 0 has the same handshape as O, and only the test source shows it as a number
        sign = np.where((sign == "O") & (src != a.hold), "0", sign)
    use = np.isin(sign, signs)
    tr = use & seen & (src != a.hold)
    groups = [(pk[tr & (src == s)], np.array([ix[c] for c in sign[tr & (src == s)]])) for s in np.unique(src[tr])]
    if a.kind == "letters":
        k, y, who, ids, n_letters = spelled(a.spelling, a.labels)
        new = who == "signer_02"
        for s in np.unique(who[~new]):
            groups.append((k[who == s], np.array([ix[c] for c in y[who == s]])))
    neg = everyday(a.everyday, 0)
    groups.append((neg, np.full(len(neg), len(signs))))
    print("[hands] training pictures", [len(g[1]) for g in groups])

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = hand_net(len(names))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
    weights = []
    for _, y_ in groups:               # every sign counts the same inside a source
        w = 1 / np.bincount(y_, minlength=len(names)).clip(1)[y_] ** 0.7
        weights.append(np.cumsum(w / w.sum()))
    for _ in range(a.steps):
        xs, ys = [], []
        for (k_, y_), w in zip(groups, weights):
            i = np.searchsorted(w, rng.random(64)).clip(max=len(y_) - 1)
            xs.append(k_[i]), ys.append(y_[i])
        x = torch.from_numpy(hand_features(jitter(np.concatenate(xs), rng)))
        loss = F.cross_entropy(net(x), torch.from_numpy(np.concatenate(ys)), label_smoothing=0.05)
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()

    net.eval()

    def prob(k_):
        with torch.no_grad():
            return net(torch.from_numpy(hand_features(k_))).softmax(-1).numpy()

    scores = {}
    te = use & (src == a.hold)
    p = prob(pk[te & seen])
    ok = p.argmax(1) == [ix[c] for c in sign[te & seen]]
    scores["photos of 4 other people"] = [int(ok.sum()), int(te.sum())]
    print("[hands] worst in photos", pd.Series(ok).groupby(sign[te & seen]).mean().sort_values().head(8).round(2).to_dict())
    if a.kind == "letters":
        p = pd.DataFrame(prob(k[new])).groupby(ids[new]).mean()
        truth = pd.Series(y[new]).groupby(ids[new]).first()
        ok = np.array([names[i] for i in p.to_numpy().argmax(1)]) == truth.to_numpy()
        scores["letters in videos of a new signer"] = [int(ok.sum()), len(ok)]
        print("[hands] by letter", pd.Series(ok).groupby(truth.to_numpy()).mean().sort_values().round(2).to_dict())
    p = prob(everyday(a.everyday, 1))
    scores["everyday hands wrongly read as a sign"] = [int(((p.argmax(1) < len(signs)) & (p.max(1) >= 0.7)).sum()), len(p)]
    for name, (n, of) in scores.items():
        print(f"[hands] {name}: {n}/{of} = {n / of:.1%}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "names": names, "scores": scores}, out / "best.pt")


if __name__ == "__main__":
    main()
