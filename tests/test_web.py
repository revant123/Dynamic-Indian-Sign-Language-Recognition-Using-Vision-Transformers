"""The website computes features in JavaScript: it must match the Python used in training."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from islvit.models.pose import features, is_signing

CORE = (Path(__file__).resolve().parents[1] / "web" / "core.js").as_uri()


def node(code: str, data):
    r = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(data), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_js_features_match_python():
    rng = np.random.default_rng(0)
    clips = []
    for case in range(6):
        k = np.concatenate([rng.random((16, 75, 2)), np.ones((16, 75, 1))], 2)
        for hand in (slice(33, 54), slice(54, 75)):
            k[rng.random(16) < case * 0.2, hand] = 0          # missed hands, up to all frames
        if case == 4:
            k[:, 11:13, 2] = 0.1                              # shoulders not visible
        clips.append(k.astype(np.float32))
    js = node(f"import {{features, isSigning}} from '{CORE}'; import fs from 'fs';"
              "const d=JSON.parse(fs.readFileSync(0)); console.log(JSON.stringify(d.map(k=>[Array.from(features(k)), k.map(isSigning)])))",
              [c.tolist() for c in clips])
    for c, (got, up) in zip(clips, js):
        assert up == [bool(is_signing(k)) for k in c]
        np.testing.assert_allclose(np.array(got).reshape(16, -1), features(c), atol=1e-3)
