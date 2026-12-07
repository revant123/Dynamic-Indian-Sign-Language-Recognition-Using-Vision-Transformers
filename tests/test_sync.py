"""Drive-sync orchestration, tested against a stand-in for rclone.

The fake supports the subcommands we use (mkdir, copy with --exclude, lsf)
on local paths with a 'remote:' prefix, which is how real rclone treats
local remotes too.
"""
from __future__ import annotations

import os
import stat
import textwrap
import time

import pytest

FAKE = textwrap.dedent(r'''
    #!/usr/bin/env python3
    import fnmatch, os, shutil, sys
    root = os.environ["FAKE_REMOTE_ROOT"]
    def p(x): return os.path.join(root, x.split(":", 1)[1]) if ":" in x else x
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "mkdir":
        os.makedirs(p(a[1]), exist_ok=True); sys.exit(0)
    if cmd == "lsf":
        sys.exit(0 if os.path.exists(p(a[1])) else 3)
    if cmd == "copy":
        src, dst = p(a[1]), p(a[2])
        ex = [a[i + 1] for i, v in enumerate(a) if v == "--exclude"]
        if not os.path.exists(src):
            print("directory not found", file=sys.stderr); sys.exit(3)
        for d, _, files in os.walk(src):
            for f in files:
                rel = os.path.relpath(os.path.join(d, f), src)
                if any(fnmatch.fnmatch(f, e) or fnmatch.fnmatch(rel, e) for e in ex):
                    continue
                os.makedirs(os.path.join(dst, os.path.dirname(rel)), exist_ok=True)
                shutil.copy2(os.path.join(d, f), os.path.join(dst, rel))
        sys.exit(0)
    sys.exit(1)
''').lstrip()


@pytest.fixture()
def fake_rclone(tmp_path, monkeypatch):
    exe = tmp_path / "rclone"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    remote_root = tmp_path / "drive"
    remote_root.mkdir()
    monkeypatch.setenv("FAKE_REMOTE_ROOT", str(remote_root))
    monkeypatch.setenv("ISLVIT_RCLONE", str(exe))
    monkeypatch.setenv("RCLONE_CONF", "[gdrive]\ntype = drive\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    import importlib
    import islvit.sync as sync
    importlib.reload(sync)  # re-read env (REMOTE, CONF_PATH)
    return sync, remote_root


def test_setup_without_secret_degrades_gracefully(monkeypatch, tmp_path):
    monkeypatch.delenv("RCLONE_CONF", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    import importlib
    import islvit.sync as sync
    importlib.reload(sync)
    assert sync.setup() is False


def test_push_pull_resume_cycle(fake_rclone, tmp_path):
    sync, remote_root = fake_rclone
    assert sync.setup()
    assert sync.CONF_PATH.read_text().startswith("[gdrive]")

    runs = tmp_path / "session1" / "runs"
    (runs / "deit_s").mkdir(parents=True)
    (runs / "deit_s" / "last.pt").write_bytes(b"epoch3")
    (runs / "deit_s" / "best.pt.tmp").write_bytes(b"half-written")   # must not be uploaded
    assert sync.push(str(runs), "runs")
    up = remote_root / "islvit" / "runs" / "deit_s"
    assert (up / "last.pt").read_bytes() == b"epoch3"
    assert not (up / "best.pt.tmp").exists()

    # A brand-new session restores the checkpoint, so training resumes.
    fresh = tmp_path / "session2" / "runs"
    assert sync.pull("runs", str(fresh))
    assert (fresh / "deit_s" / "last.pt").read_bytes() == b"epoch3"
    assert sync.exists("runs/deit_s")

    # Pulling a path that was never uploaded is fine (first ever run).
    assert sync.pull("nothing_yet", str(tmp_path / "empty"))


def test_background_sync_uploads_periodically_and_on_stop(fake_rclone, tmp_path):
    sync, remote_root = fake_rclone
    assert sync.setup()
    runs = tmp_path / "runs"
    runs.mkdir()
    bg = sync.BackgroundSync(str(runs), "runs", every_s=1)
    (runs / "a.txt").write_text("1")
    time.sleep(2.5)
    assert (remote_root / "islvit" / "runs" / "a.txt").exists()
    (runs / "b.txt").write_text("2")
    bg.stop()                                   # final push catches the last file
    assert (remote_root / "islvit" / "runs" / "b.txt").exists()
    assert bg.pushes >= 2
