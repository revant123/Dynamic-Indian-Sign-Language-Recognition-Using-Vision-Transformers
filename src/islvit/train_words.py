"""Train the ~500-word model on ISL-Connect, INCLUDE-50 and the outside clips, with a "none" answer for hands that are not signing.

    python -m islvit.train_words --isl-connect big/ --manifest data/include50.csv --keypoints runs/keypoints16.npz \
        --outside data/outside.csv --outside-keypoints runs/outside16.npz --everyday hmk/ --spelling fsk/ --out runs/words

Clips are kept in memory and changed (turned, stretched, cut short, mirrored) in batches on the GPU or CPU.
Signers never cross between train, val and test. The best step is chosen on validation signers only.
"""
from __future__ import annotations

import argparse
import glob
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .models.pose import FEAT_DIM, PoseClassifier, features, is_signing, mirror, trim
from .utils import seed_everything

T = 16
# ISL-Connect words signed the same way (paper, appendix A), and spellings to show
SAME = {"Lady": "Woman", "Female": "Woman", "After": "Next", "Over": "Finish", "Some": "Few", "Big": "Large",
        "Alot": "Large", "This": "It", "That": "It", "Glove": "Gloves", "Byte": "Bite"}
SHOW = {"Goodmorning": "Good morning", "Goodafternoon": "Good afternoon", "Goodevening": "Good evening",
        "Goodnight": "Good night", "Thankyou": "Thank you", "Washface": "Wash face", "Washhands": "Wash hands",
        "Bullockcart": "Bullock cart", "Hideandseek": "Hide and seek", "Youngersister": "Younger sister",
        "Photgraph": "Photograph", "Tootbrush": "Toothbrush", "Bandaid": "Band-aid", "Jewelery": "Jewellery", "Birds": "Bird"}
# INCLUDE-50 word -> word in this model. The rest keep their own name.
INCLUDE = {"big large": "Large", "small little": "Small", "Store or Shop": "Shop", "it": "It", "Good Morning": "Good morning",
           "T-Shirt": "T-shirt", "Fall": "Autumn", "train ticket": "Train ticket", "you (plural)": "You all"}


def word(w: str) -> str:
    w = SAME.get(w, w)
    return SHOW.get(w, w)


def include_word(w: str) -> str:
    return INCLUDE.get(w, w if w[0].isupper() else w.capitalize())


def pick(k: np.ndarray, n: int = T) -> np.ndarray:
    return k[np.linspace(0, len(k) - 1, n).round().astype(int)]


def signed(k: np.ndarray, pad: int = 4) -> np.ndarray | None:
    """The part with raised hands, as the website cuts it (12-15 pictures a second, 0.3 s margin)."""
    up = [i for i in range(len(k)) if is_signing(k[i])]
    return k[max(up[0] - pad, 0): up[-1] + pad + 1] if len(up) >= 3 else None


def load_connect(folder: str):
    clips, meta, idle = [], [], []
    for f in sorted(glob.glob(f"{folder}/0*.npz")):
        z = np.load(f)
        for k, m in zip(np.split(z["k"], np.cumsum(z["n"])[:-1]), z["meta"]):
            k = k.astype(np.float32)
            s = signed(k)
            meta.append((m[0], word(m[1]), m[2]))
            clips.append(None if s is None else pick(s, 24).astype(np.float16))
    return clips, pd.DataFrame(meta, columns=["split", "word", "signer"])


def windows(files: list[str], rng, per_clip: int = 4) -> list[np.ndarray]:
    """Random 0.7-4 s windows in which a hand is up, from videos where nobody signs a known word."""
    out = []
    for f in files:
        k = np.load(f)["k"].astype(np.float32)
        if k.ndim != 3:
            continue
        for _ in range(per_clip):
            n = min(len(k), rng.integers(9, 48))
            if n < 8:
                break
            i = rng.integers(0, len(k) - n + 1)
            if sum(is_signing(x) for x in k[i:i + n]) >= 3:
                out.append(pick(k[i:i + n], 24))
    return out


def raised(x: np.ndarray, rise: int, fall: int) -> np.ndarray:
    """The same held hand, but coming up from the hip in `rise` pictures and going down in `fall`."""
    down = np.zeros(len(x))
    down[:rise] = np.linspace(1, 0, rise + 1)[:rise]
    if fall:
        down[-fall:] = np.linspace(0, 1, fall + 1)[1:]
    x = x.copy()
    hip = x[:, 11:13, 1].mean(1) + 2.2 * np.maximum(np.hypot(*(x[:, 11, :2] - x[:, 12, :2]).T), 0.05)
    for h, wrist in ((33, 15), (54, 16)):
        dy = down * np.maximum(hip - x[:, h, 1], 0) * (x[:, h, 2] > 0)
        x[:, [*range(h, h + 21), *range(wrist, 23, 2)], 1] += dy[:, None]
    return x


def change(k: np.ndarray, rng: np.random.Generator, kind: np.ndarray) -> np.ndarray:
    """(N, 24, 75, 3) -> (N, 16, 75, 3). kind 0: a sign; 1: a hand held still, or raised, held and lowered; 2: a hand seen for a moment; 3: two half signs."""
    n = len(k)
    out = np.empty((n, T, 75, 3), np.float32)
    for i in range(n):
        x = k[i]
        if kind[i] == 1:
            x = np.repeat(x[rng.integers(4, 20)][None], T, 0).copy()
            x[..., :2] += np.cumsum(rng.normal(0, 0.003, (T, 1, 2)), 0) * (x[..., 2:] > 0)
            if rng.random() < 0.7:
                x = raised(x, rng.integers(2, 8), rng.integers(0, 6))
        elif kind[i] == 2:
            x = pick(x).copy()
            keep = np.zeros(T, bool)
            s = rng.integers(0, T - 3)
            keep[s:s + rng.integers(1, 4)] = True
            x[~keep, 33:] = 0
        elif kind[i] == 3:
            x = np.concatenate([x[rng.integers(11, 15):], k[rng.integers(n)][:rng.integers(9, 13)]])
            x = pick(x)
        else:
            end = rng.uniform(0.4, 1) if rng.random() < 0.4 else 1.0
            a, b = rng.uniform(0, 0.2) * 23, end * 23 - rng.uniform(0, 0.15) * 23
            t = np.linspace(a, max(b, a + 6), T)
            if rng.random() < 0.25:                    # hands held still for a moment at the end
                t = np.minimum(np.linspace(a, a + (t[-1] - a) * rng.uniform(1.1, 1.5), T), t[-1])
            x = x[np.clip((t + rng.normal(0, 0.25, T)).round(), 0, 23).astype(int)]
        out[i] = mirror(x) if rng.random() < 0.3 else x
    vis = out[..., 2:] > 0
    c = np.where(vis, out[..., :2], 0).sum((1, 2)) / vis.sum((1, 2)).clip(1)
    a = np.deg2rad(rng.uniform(-13, 13, n))
    m = np.stack([np.stack([np.cos(a), -np.sin(a)], 1), np.stack([np.sin(a), np.cos(a)], 1)], 1)
    m[:, :, 0] *= rng.uniform(0.75, 1.15, n)[:, None]
    xy = np.einsum("ntpd,ned->ntpe", out[..., :2] - c[:, None, None], m)
    xy += rng.normal(0, 0.003, xy.shape)
    out[..., :2] = np.where(vis, xy + 0.5, 0)
    for s in (slice(33, 54), slice(54, 75)):
        out[rng.random((n, T)) < 0.1, s] = 0
    return out


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, folder: str, share: list[float], bs: int, none: int, seed: int) -> None:
        self.folder, self.share, self.bs, self.none, self.seed = folder, share, bs, none, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        g = np.random.default_rng([self.seed, info.id if info else 0])
        pool = [(np.load(f"{self.folder}/k{i}.npy", mmap_mode="r"), np.load(f"{self.folder}/y{i}.npy")) for i in range(len(self.share))]
        while True:
            src = g.choice(len(pool), self.bs, p=self.share)
            ks, ys = [], []
            for s, (k, y) in enumerate(pool):
                i = g.integers(0, len(y), (src == s).sum())
                ks.append(k[i]), ys.append(y[i])
            k, y = np.concatenate(ks).astype(np.float32), np.concatenate(ys)
            kind = np.where(y == self.none, 0, g.choice(4, len(y), p=[0.86, 0.08, 0.03, 0.03]))
            x = change(k, g, kind)
            yield torch.from_numpy(np.stack([features(v) for v in x])), torch.from_numpy(np.where(kind > 0, self.none, y))


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("isl-connect", "manifest", "keypoints", "outside", "outside-keypoints", "everyday", "spelling", "out"):
        ap.add_argument(f"--{f}", required=True)
    ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    seed_everything(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    clips, con = load_connect(a.isl_connect)
    inc = pd.read_csv(a.manifest)
    out = pd.read_csv(a.outside)
    names = sorted(set(con.word) | {include_word(w) for w in inc.label}, key=str.lower) + ["none"]
    ix = {w: i for i, w in enumerate(names)}
    none = ix["none"]
    print(f"[words] {len(names) - 1} words | {device}", con.split.value_counts().to_dict(), "| no raised hand:",
          sum(c is None for c in clips), flush=True)

    def points(df, path):
        z = np.load(path)
        pos = {v: i for i, v in enumerate(z["video_ids"])}
        return [trim(k.astype(np.float32)) for k in z["kps"][[pos[v] for v in df.video_id]]]

    ik, ok = points(inc, a.keypoints), points(out, a.outside_keypoints)
    iy, oy = np.array([ix[include_word(w)] for w in inc.label]), np.array([ix[include_word(w)] for w in out.label])
    cy = np.array([ix[w] for w in con.word])

    def part(split):
        i = [j for j in np.flatnonzero(con.split == split) if clips[j] is not None]
        return np.stack([clips[j] for j in i]), cy[i]

    hm, fs = sorted(glob.glob(f"{a.everyday}/*.npz")), sorted(glob.glob(f"{a.spelling}/*.npz"))
    who = pd.read_csv(Path(a.spelling).parent / "signer_split.csv").set_index("uid").signer
    fs_new = [f for f in fs if who[Path(f).stem] == "signer_02"]
    fs_tr = [f for f in fs if who[Path(f).stem] != "signer_02"]
    neg = np.stack(windows(hm[: len(hm) // 2], rng, 8) + windows(fs_tr, rng, 2))
    big = lambda ks: np.stack([pick(k, 24) for k in ks])
    ck_, cy_ = part("train")
    use_i, use_o = (inc.split == "train").to_numpy(), (out.split == "train").to_numpy() & (out.source != "isl_connect").to_numpy()
    pool = [(ck_, cy_), (big([k for k, u in zip(ik, use_i) if u]), iy[use_i]), (big([k for k, u in zip(ok, use_o) if u]), oy[use_o]),
            (neg.astype(np.float16), np.full(len(neg), none))]
    share = [0.70, 0.12, 0.05, 0.13]
    print("[words] training clips", [len(y) for _, y in pool], flush=True)

    tests = {}
    for s in ("val", "test"):
        k, y = part(s)
        tests[s, "connect"] = [pick(x) for x in k], y
        tests[s, "include"] = [k for k, u in zip(ik, inc.split == s) if u], iy[(inc.split == s).to_numpy()]
        for src in ("bridgeconn", "webcam_a"):
            u = ((out.split == s) & (out.source == src)).to_numpy()
            if u.any():
                tests[s, src] = [k for k, q in zip(ok, u) if q], oy[u]
    r2 = np.random.default_rng(1)
    half = hm[len(hm) // 2:]
    tests["val", "everyday"] = [pick(x) for x in windows(half[::2], r2)], None
    tests["test", "everyday"] = [pick(x) for x in windows(half[1::2], r2)], None
    tests["test", "spelling"] = [pick(x) for x in windows(fs_new, r2, 1)], None
    tests = {n: (torch.from_numpy(np.stack([features(k.astype(np.float32)) for k in ks])), y) for n, (ks, y) in tests.items()}

    tmp = tempfile.TemporaryDirectory()          # shared by the loader processes instead of copied into each
    for i, (k, y) in enumerate(pool):
        np.save(f"{tmp.name}/k{i}.npy", k), np.save(f"{tmp.name}/y{i}.npy", y)
    del pool, clips, ck_
    loader = iter(torch.utils.data.DataLoader(Batches(tmp.name, share, a.bs, none, a.seed), batch_size=None, num_workers=a.workers, prefetch_factor=4))
    model = PoseClassifier(len(names), dim=256, depth=4, dropout=0.2, max_len=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.08)
    avg = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))

    @torch.no_grad()
    def prob(x):
        avg.eval()
        return torch.cat([avg(b.to(device)).softmax(-1).cpu() for b in x.split(512)]).numpy()

    def report(split):
        r = {}
        for (s, n), (x, y) in tests.items():
            if s != split:
                continue
            p = prob(x)
            if y is None:
                r[n + "_false"] = float(((p.argmax(1) != none) & (p.max(1) >= 0.6)).mean())
            else:
                rank = ((-p).argsort(1) == y[:, None]).argmax(1)
                r[n], r[n + "_top3"] = float((rank < 1).mean()), float((rank < 3).mean())
        return r

    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    best, t0, tot = -1.0, time.time(), 0.0
    for step in range(1, a.steps + 1):
        x, y = next(loader)
        model.train()
        loss = F.cross_entropy(model(x.to(device)), y.to(device), label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        avg.update_parameters(model)
        tot += loss.item()
        if step % 500 == 0:
            v = report("val")
            score = v["connect"] + 0.3 * v["include"] - 0.3 * v["everyday_false"]
            print(f"[words] {step} loss {tot / 500:.3f} {time.time() - t0:.0f}s", {k: round(q, 3) for k, q in v.items()}, flush=True)
            tot = 0.0
            if score > best:
                best = score
                torch.save({"model": avg.module.state_dict(), "names": names, "val": v, "step": step}, dest / "best.pt")
    ck = torch.load(dest / "best.pt", map_location=device, weights_only=False)
    avg.module.load_state_dict(ck["model"])
    res = {"step": ck["step"], "val": ck["val"], "test": report("test")}
    n, (x, y) = "connect", tests["test", "connect"]
    ok_ = prob(x).argmax(1) == y
    res["by_word"] = pd.Series(ok_).groupby([names[i] for i in y]).mean().round(2).to_dict()
    (dest / "results.json").write_text(json.dumps(res, indent=1))
    print("[words] TEST", {k: round(q, 3) for k, q in res["test"].items()})


if __name__ == "__main__":
    main()
