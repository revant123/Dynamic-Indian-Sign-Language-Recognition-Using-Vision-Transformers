"""Back up runs to Google Drive with rclone, so a stopped Kaggle session can resume.

One-time setup (on your laptop):
    1. Install rclone (https://rclone.org/install/).
    2. rclone config create gdrive drive scope=drive     # opens a browser to sign in
    3. rclone config show gdrive                          # copy everything it prints
    4. Kaggle notebook -> Add-ons -> Secrets -> add a secret named RCLONE_CONF
       with that text as its value, and tick it for both notebooks.

In a notebook:
    from islvit import sync
    if sync.setup():                                  # installs rclone, writes the config
        sync.pull('runs', '/kaggle/working/runs')     # restore earlier progress
        bg = sync.BackgroundSync('/kaggle/working/runs', 'runs', every_s=300)
        ...                                           # train
        bg.stop()                                     # final upload

Everything lives under ``gdrive:islvit/`` (change with ISLVIT_REMOTE).
Checkpoints are written atomically (``*.tmp`` then rename), and ``*.tmp``
files are never uploaded, so a copy taken mid-save is never corrupt.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

REMOTE = os.environ.get("ISLVIT_REMOTE", "gdrive:islvit")
CONF_PATH = Path.home() / ".config" / "rclone" / "rclone.conf"
EXCLUDES = ["*.tmp", "*.part", "**/__pycache__/**"]
# GitHub release, not downloads.rclone.org: that site answers 403 to Python's urllib
RCLONE_URL = "https://github.com/rclone/rclone/releases/download/v1.76.1/rclone-v1.76.1-linux-amd64.zip"
RCLONE_SHA256 = "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"


def _rclone() -> str:
    return os.environ.get("ISLVIT_RCLONE", "rclone")


def install_rclone(dest: str = "/usr/local/bin") -> str:
    if shutil.which(_rclone()):
        return shutil.which(_rclone())
    zpath = "/tmp/rclone.zip"
    urllib.request.urlretrieve(RCLONE_URL, zpath)
    if hashlib.sha256(Path(zpath).read_bytes()).hexdigest() != RCLONE_SHA256:
        raise RuntimeError("rclone download does not match its checksum")
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith("/rclone"))
        target = Path(dest) / "rclone"
        with z.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    target.chmod(target.stat().st_mode | stat.S_IEXEC)
    return str(target)


def _read_secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def _run(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([_rclone(), *args], capture_output=True, text=True, check=check)


def remote_path(sub: str) -> str:
    return f"{REMOTE.rstrip('/')}/{sub.strip('/')}" if sub else REMOTE


def setup(secret_name: str = "RCLONE_CONF") -> bool:
    """Install rclone, write its config from a Kaggle secret / env var, test the remote.

    Returns False (and prints why) instead of raising, so training still runs
    without Drive; the Kaggle output folder is then the only copy.
    """
    conf = _read_secret(secret_name)
    if not conf and not CONF_PATH.exists():
        print(f"[sync] no {secret_name} secret found: Drive backup is OFF (see islvit/sync.py for setup)")
        return False
    try:
        install_rclone()
    except Exception as e:
        print(f"[sync] could not install rclone ({e}): Drive backup is OFF")
        return False
    if conf:
        CONF_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONF_PATH.write_text(conf if conf.endswith("\n") else conf + "\n")
    r = _run(["mkdir", REMOTE], check=False)
    if r.returncode != 0:
        print(f"[sync] remote {REMOTE} not reachable: {r.stderr.strip()[-300:]}\n[sync] Drive backup is OFF")
        return False
    print(f"[sync] Drive backup ON -> {REMOTE}")
    return True


def push(local: str, sub: str) -> bool:
    """Copy new/changed files from `local` to the remote (never deletes on the remote)."""
    if not Path(local).exists():
        return True
    args = ["copy", local, remote_path(sub), "--transfers", "4", "--checkers", "8"]
    for e in EXCLUDES:
        args += ["--exclude", e]
    r = _run(args, check=False)
    if r.returncode != 0:
        print(f"[sync] push failed: {r.stderr.strip()[-300:]}")
    return r.returncode == 0


def pull(sub: str, local: str) -> bool:
    """Copy everything under the remote path into `local` (restores progress)."""
    Path(local).mkdir(parents=True, exist_ok=True)
    r = _run(["copy", remote_path(sub), local, "--transfers", "4"], check=False)
    if r.returncode != 0 and "directory not found" not in r.stderr:
        print(f"[sync] pull failed: {r.stderr.strip()[-300:]}")
        return False
    n = sum(1 for _ in Path(local).rglob("*") if _.is_file())
    print(f"[sync] restored {remote_path(sub)} -> {local} ({n} files present)")
    return True


def exists(sub: str) -> bool:
    return _run(["lsf", remote_path(sub)], check=False).returncode == 0


class BackgroundSync:
    """Upload `local` to the remote every `every_s` seconds from a daemon thread."""

    def __init__(self, local: str, sub: str, every_s: int = 300) -> None:
        self.local, self.sub, self.every_s = local, sub, every_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.pushes = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[sync] backing up {local} -> {remote_path(sub)} every {every_s}s")

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self.now()

    def now(self) -> None:
        with self._lock:
            if push(self.local, self.sub):
                self.pushes += 1

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.now()
        print(f"[sync] final backup done ({self.pushes} uploads this session)")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Google Drive backup via rclone")
    ap.add_argument("cmd", choices=["setup", "push", "pull"])
    ap.add_argument("--local")
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "setup":
        raise SystemExit(0 if setup() else 1)
    ok = push(a.local, a.sub) if a.cmd == "push" else pull(a.sub, a.local)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
