"""Short reference videos for the website, cut from the project's own datasets.

    python -m islvit.data.reference_clips --words runs/words --out web/signs

For each word the website knows, clips are tried in this order: the ISLRTC dictionary, ISL-Connect, INCLUDE.
Signs differ by region, so the word model checks each clip and the first one it reads as that word is kept: the learner
then sees a sign the studio accepts. If none passes, the clip where the word scored highest is kept and marked unchecked.
Numbers come from ISLRTC. Letters come from ISL-Fingerspelling (CC BY-NC 4.0): the long takes of each letter are checked
by the letter model and the best one is slowed down.
Finished words are skipped, so the command can be run again after a stop. Needs ffmpeg.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import torch

from ..models.hands import hand_features, hand_net
from ..models.pose import PoseClassifier, features, is_signing
from ..train_words import include_word, word
from . import isl_connect

GOV, CONNECT = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded", "bsenselab/ISL-Connect-videos"
SPELLING = "kirandevraj/ISL-Fingerspelling"
REPOS = {"islrtc": GOV, "isl_connect": CONNECT, "isl_fingerspelling": SPELLING}
ZENODO = "https://zenodo.org/api/records/4010759/files/{}/content"
DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()
SURE = 0.5                       # the chance the studio needs before it answers
BROKEN = (OSError, HTTPException)  # a download that failed or stopped half way
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def read(url: str, headers: dict | None = None, tries: int = 5) -> bytes:
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as r:
                return r.read()
        except BROKEN:
            if n == tries - 1:
                raise
            time.sleep(2 * (n + 1))


class Remote(io.RawIOBase):
    """A file on the web that zipfile can read in pieces, so one video does not need its whole 1 GB zip."""
    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, n, whence=0):
        self.at = n + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, b):
        end = min(self.at + len(b), self.size)
        if end <= self.at:
            return 0
        data = read(self.url, {"Range": f"bytes={self.at}-{end - 1}"})
        b[:len(data)] = data
        self.at += len(data)
        return len(data)


def listing(repo: str) -> list[str]:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=120) as r:
        return [s["rfilename"] for s in json.load(r)["siblings"] if s["rfilename"].endswith(".mp4")]


def candidates(names: list[str]) -> dict[str, list[tuple[str, str]]]:
    """word -> [(source, path)], best first."""
    out = {w: [] for w in names}
    by = {norm(w): w for w in names}
    for f in sorted(listing(GOV), key=len):                       # "Bank.mp4" before "Bank_(Sign_2).mp4"
        w = by.get(norm(re.sub(r"\(.*", "", f.split("/")[-1][:-4])))
        if w and len(out[w]) < 3:
            out[w].append(("islrtc", f))
    connect: dict[str, dict[str, str]] = {}
    for f in sorted(listing(CONNECT)):
        user, name = f.split("/")
        w = word(name.split("__")[0])
        if w in out:
            connect.setdefault(w, {}).setdefault(user, f)         # one clip per signer
    for w, users in connect.items():
        out[w] += [("isl_connect", f) for f in list(users.values())[:4]]
    return out


def fetch(source: str, path: str, dest: Path) -> None:
    if source == "include":
        part, name = path.split("!")
        with zipfile.ZipFile(io.BufferedReader(Remote(ZENODO.format(part)), 1 << 20)) as z:
            dest.write_bytes(z.read(name))
        return
    url = f"https://huggingface.co/datasets/{REPOS[source]}/resolve/main/{urllib.parse.quote(path)}"
    dest.write_bytes(read(url))


def span(times: np.ndarray, kps: np.ndarray) -> tuple[float, float] | None:
    """When the hands are up, with a little room on both sides."""
    up = [t for t, k in zip(times, kps) if is_signing(k)]
    return (max(0.0, up[0] - 0.35), up[-1] + 0.35) if len(up) >= 3 else None


def cut(src: Path, dest: Path, start: float, end: float, slow: float = 1) -> None:
    """Small silent H.264 clip that every browser plays."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{min(end - start, 8):.2f}", "-i", str(src), "-an", "-map_metadata", "-1",
                    "-vf", f"setpts={slow}*PTS,scale=-2:360,fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "29", "-threads", "2",
                    "-movflags", "+faststart", str(dest)], check=True)


def slug(w: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", w.lower()).strip("-")


def include_videos(missing: set[str]) -> dict[str, tuple[str, str]]:
    """Find INCLUDE videos for words that the other two datasets lack, by reading only each zip's table of contents."""
    with urllib.request.urlopen("https://zenodo.org/api/records/4010759", timeout=60) as r:
        parts = [f["key"] for f in json.load(r)["files"] if f["key"].endswith(".zip")]
    found: dict[str, tuple[str, str]] = {}
    for part in sorted(parts):
        if missing <= found.keys():
            break
        with zipfile.ZipFile(io.BufferedReader(Remote(ZENODO.format(part)), 1 << 20)) as z:
            for n in z.namelist():
                m = re.search(r"/\d+\. ([^/]+)/[^/]+\.mov$", n, re.I)
                w = m and include_word(m[1].strip())
                if w in missing:
                    found.setdefault(w, ("include", f"{part}!{n}"))
    return found


def hands(folder: str, kps: np.ndarray, sign: str) -> float:
    """How sure the letter or number model is of this sign, averaged over the pictures that show a hand."""
    ck = torch.load(Path(folder) / "best.pt", map_location="cpu", weights_only=False)
    net = hand_net(len(ck["names"]))
    net.load_state_dict(ck["model"])
    k = kps[(kps[:, [33, 54], 2] > 0).any(1)]
    if not len(k):
        return 0.0
    with torch.no_grad():
        p = net.eval()(torch.from_numpy(hand_features(k))).softmax(-1)[:, ck["names"].index(sign)].numpy()
    return float(np.sort(p)[-max(1, len(p) // 2):].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", required=True, help="folder with the word model's best.pt")
    ap.add_argument("--letters", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="just these words")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "words").mkdir(parents=True, exist_ok=True)
    index = out / "signs.json"
    done = json.loads(index.read_text()) if index.exists() else {"words": {}, "letters": {}, "numbers": {}}
    ck = torch.load(Path(a.words) / "best.pt", map_location="cpu", weights_only=False)
    names = ck["names"]
    model = PoseClassifier(len(names), dim=256, depth=4, dropout=0.2, max_len=32)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.set_num_threads(1)
    plan = candidates([w for w in names if w != "none"])
    lost = {w for w, c in plan.items() if not c}
    if lost - done["words"].keys() and not a.only:
        for w, c in include_videos(lost).items():
            plan[w].append(c)
    todo = [w for w in (a.only or plan) if w not in done["words"]]
    print(f"[clips] {len(todo)} words to do, {len(done['words'])} done", flush=True)

    lock = Lock()

    def save(kind: str, sign: str, entry: dict) -> None:
        with lock:
            done[kind][sign] = entry
            index.write_text(json.dumps(done, indent=0, sort_keys=True, ensure_ascii=False) + "\n")

    with ProcessPoolExecutor(a.workers, initializer=isl_connect._init) as pool, tempfile.TemporaryDirectory() as tmp:
        def one(w: str) -> None:
            best, kept = None, Path(tmp) / f"{slug(w)}.best"
            for source, path in plan[w]:
                raw = Path(tmp) / f"{slug(w)}.video"
                try:
                    fetch(source, path, raw)
                    times, kps = pool.submit(isl_connect.track, str(raw)).result()
                except BROKEN as e:
                    print(f"[clips] {w}: {path}: {e}", flush=True)
                    continue
                at = span(times, kps) if len(kps) else None
                if at is None:
                    continue
                with torch.no_grad():
                    x = torch.from_numpy(features(isl_connect.signed_part(times, kps)))[None]
                    p = model(x).softmax(-1)[0]
                score = float(p[names.index(w)])
                ok = names[int(p.argmax())] == w and score >= SURE
                if best is None or score > best[0]:
                    best = (score, ok, source, path, at)
                    raw.replace(kept)
                if ok:
                    break
            if best is None:
                print(f"[clips] {w}: no usable video", flush=True)
                return
            score, ok, source, path, at = best
            cut(kept, out / "words" / f"{slug(w)}.mp4", *at)
            kept.unlink()
            save("words", w, {"file": f"words/{slug(w)}.mp4", "from": source, "path": path, "checked": ok, "p": round(score, 2)})
            print(f"[clips] {len(done['words'])} {w} {source} {score:.2f} {'ok' if ok else 'UNCHECKED'}", flush=True)

        def number(d: str) -> None:
            path = f"Numbers/{d}_{DIGITS[int(d)]}.mp4" if d != "0" else "Z/Zero.mp4"
            raw = Path(tmp) / f"number{d}"
            fetch("islrtc", path, raw)
            times, kps = pool.submit(isl_connect.track, str(raw)).result()
            p = hands(a.numbers, kps, d)
            cut(raw, out / "numbers" / f"{d}.mp4", *span(times, kps))
            save("numbers", d, {"file": f"numbers/{d}.mp4", "from": "islrtc", "path": path, "checked": p >= 0.5, "p": round(p, 2)})
            print(f"[clips] number {d} {p:.2f}", flush=True)

        def letter(c: str) -> None:
            best = None
            for g in takes[takes.letter == c].nlargest(8, "n").itertuples():
                raw, path = Path(tmp) / f"letter{c}", f"videos/{g.uid}.mp4"
                fetch("isl_fingerspelling", path, raw)
                fps = float(isl_connect.cv2.VideoCapture(str(raw)).get(isl_connect.cv2.CAP_PROP_FPS)) or 25.0
                times, kps = pool.submit(isl_connect.track, str(raw), 30.0).result()
                start, end = g.start_frame / fps, (g.end_frame + 1) / fps
                p = hands(a.letters, kps[(times >= start) & (times <= end)], c)
                if best is None or p > best[0]:
                    best = (p, path, start, end)
                    raw.replace(Path(tmp) / f"letter{c}.best")
            p, path, start, end = best
            cut(Path(tmp) / f"letter{c}.best", out / "letters" / f"{c.lower()}.mp4", start, end, slow=3)
            save("letters", c, {"file": f"letters/{c.lower()}.mp4", "from": "isl_fingerspelling", "path": path, "checked": p >= 0.5, "p": round(p, 2)})
            print(f"[clips] letter {c} {p:.2f} {end - start:.2f}s", flush=True)

        with ThreadPoolExecutor(6) as threads:
            jobs = [threads.submit(one, w) for w in todo]
            if not a.only:
                takes = pd.read_csv(f"https://huggingface.co/datasets/{SPELLING}/resolve/main/letter_annotations.csv")
                takes = takes.assign(letter=takes.letter.astype(str).str.upper(), n=takes.end_frame - takes.start_frame)
                jobs += [threads.submit(number, d) for d in "0123456789" if d not in done["numbers"]]
                jobs += [threads.submit(letter, c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in done["letters"]]
            for j in jobs:
                j.result()


if __name__ == "__main__":
    main()
