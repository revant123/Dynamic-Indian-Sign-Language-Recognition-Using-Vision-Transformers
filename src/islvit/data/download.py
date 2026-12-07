"""Download only the videos listed in a manifest from the INCLUDE Zenodo record.

The full dataset is 56.8 GB in many zip parts, which does not fit a free
Colab disk plus a 15 GB Google Drive comfortably. This script fetches one zip
at a time, extracts only the videos the manifest asks for (e.g. INCLUDE-50),
deletes the zip, and records progress so a disconnected Colab session can
resume where it stopped. Peak disk use is roughly one zip part.
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .metadata import norm_key

ZENODO_RECORD = "4010759"


def list_record_files(record: str = ZENODO_RECORD) -> list[dict]:
    url = f"https://zenodo.org/api/records/{record}"
    with urllib.request.urlopen(url, timeout=60) as r:
        meta = json.load(r)
    files = []
    for f in meta.get("files", []):
        name = f.get("key") or f.get("filename")
        link = f.get("links", {}).get("self") or f.get("links", {}).get("download")
        files.append({"name": name, "url": link, "size": f.get("size", 0)})
    return files


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.rename(dest)


def fetch(manifest: str, out_root: str, work_dir: str = "/content/tmp_zips",
          only: list[str] | None = None) -> None:
    df = pd.read_csv(manifest)
    wanted = {norm_key(p): p for p in df["rel_path"]}
    out_root_p, work = Path(out_root), Path(work_dir)
    out_root_p.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    done_file = out_root_p / ".downloaded_parts.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()

    have = {k for k, rel in wanted.items() if (out_root_p / rel).exists()}
    print(f"[download] {len(have)}/{len(wanted)} wanted videos already present")

    for f in list_record_files():
        name = f["name"]
        if name.lower().endswith(".csv") or "split" in name.lower():
            dest = out_root_p / name
            if not dest.exists():
                print(f"[download] split file {name}")
                _download(f["url"], dest)
            continue
        if not name.lower().endswith(".zip") or name in done:
            continue
        if only and not any(name.lower().startswith(o.lower()) for o in only):
            continue
        if have >= set(wanted):
            break
        zpath = work / name
        print(f"[download] {name} ({f['size'] / 1e9:.2f} GB)")
        _download(f["url"], zpath)
        n = 0
        with zipfile.ZipFile(zpath) as z:
            for m in z.infolist():
                k = norm_key(m.filename)
                if m.is_dir() or k not in wanted or k in have:
                    continue
                target = out_root_p / wanted[k]
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)
                have.add(k)
                n += 1
        zpath.unlink()
        with open(done_file, "a") as fh:
            fh.write(name + "\n")
        print(f"[download]   kept {n} videos; total {len(have)}/{len(wanted)}")

    missing = set(wanted) - have
    if missing:
        print(f"[download] WARNING: {len(missing)} videos not found in any zip, e.g. {sorted(missing)[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="where videos are written, keeping <Category>/<label>/<file>")
    ap.add_argument("--work-dir", default="/content/tmp_zips")
    ap.add_argument("--only", nargs="*", help="only zip parts whose names start with these prefixes")
    ap.add_argument("--list", action="store_true", help="just list the Zenodo files")
    a = ap.parse_args()
    if a.list:
        for f in list_record_files():
            print(f"{f['size'] / 1e9:7.2f} GB  {f['name']}")
        return
    fetch(a.manifest, a.out, a.work_dir, a.only)


if __name__ == "__main__":
    main()
