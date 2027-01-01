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


WEB = Path(__file__).resolve().parents[1] / "web"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")


@needs_node
def test_js_hand_features_match_python():
    from islvit.models.hands import hand_features
    rng = np.random.default_rng(1)
    k = np.concatenate([rng.random((6, 75, 2)), np.ones((6, 75, 1))], 2).astype(np.float32)
    k[1, 33:54] = 0
    k[2, 54:75] = 0
    k[3, 33:] = 0
    js = node(f"import {{handFeatures}} from '{CORE}'; import fs from 'fs';"
              "console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(k=>Array.from(handFeatures(k)))))", k.tolist())
    np.testing.assert_allclose(np.array(js), hand_features(k), atol=1e-4)


def stream(parts):
    """parts: (seconds, what) at 15 pictures a second -> [{t, k}]. The right hand rests, signs, holds still or is imagined."""
    out = []
    for seconds, what in parts:
        for _ in range(int(seconds * 15)):
            i = len(out)
            k = np.zeros((75, 3))
            k[11], k[12] = (0.6, 0.4, 1), (0.4, 0.4, 1)
            hand = {"rest": (0.4, 0.95), "sign": (0.4 + 0.1 * np.sin(i), 0.45), "still": (0.4, 0.45), "ghost": (0.9, 0.2), "nobody": (0.4, 0.45)}[what]
            k[16] = (0.4, 0.95, 1) if what == "ghost" else (*hand, 1)
            k[54:75] = (*hand, 1)
            if what == "nobody":
                k[11, 2] = k[12, 2] = 0.1
            out.append({"t": i * 1000 / 15, "k": k.tolist()})
    return out


@needs_node
def test_cutter_finds_signs_and_ignores_the_rest():
    cases = {
        "lowered": stream([(1, "rest"), (1.5, "sign"), (1, "rest"), (1.5, "sign"), (1, "rest")]),
        "raised": stream([(1, "rest"), (1.5, "sign"), (1, "still"), (1.5, "sign"), (1, "rest")]),
        "ghost": stream([(1, "rest"), (3, "ghost"), (1, "rest")]),
        "blink": stream([(1, "rest"), (0.14, "sign"), (1, "rest")]),
        "nobody": stream([(3, "nobody")]),
        "held still": stream([(1, "rest"), (2, "still"), (1, "rest")]),
        "quarter second": stream([(1, "rest"), (0.27, "sign"), (1, "rest")]),
    }
    got = node(f"import {{Cutter}} from '{CORE}'; import fs from 'fs'; const d=JSON.parse(fs.readFileSync(0)), o={{}};"
               "for (const n in d) { const c=new Cutter(); o[n]=0; for (const f of d[n]) if (c.push(f).done) o[n]++; if (c.finish()) o[n]++; }"
               "console.log(JSON.stringify(o))", cases)
    assert got == {"lowered": 2, "raised": 2, "ghost": 0, "blink": 0, "nobody": 0, "held still": 0, "quarter second": 0}


@needs_node
def test_speller_types_steady_letters_once():
    a, b, none = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    seq = [a] * 20 + [b] * 20 + [none] * 5 + [b] * 20 + [None] * 30 + [a] * 20 + [a, b] * 10
    got = node(f"import {{Speller}} from '{CORE}'; import fs from 'fs'; const s=new Speller(['A','B','none']); let o='';"
               "JSON.parse(fs.readFileSync(0)).forEach((p,i)=>{const r=s.push(i*50,p); if(r.space)o+=' '; if(r.add)o+=r.add;}); console.log(JSON.stringify(o))", seq)
    assert got == "ABB A"


@needs_node
def test_sentences():
    cases = {
        "I|School|Go": "I go to school.", "Yesterday|I|Market|Go": "I went to the market yesterday.",
        "Mother|Food|Cook": "The mother cooks food.", "I|Tomorrow|Water|Drink": "I will drink water tomorrow.",
        "You|Deaf": "You are deaf.", "He|Doctor": "He is a doctor.", "Hello|I|#RAVI": "Hello! I am Ravi.",
        "You|Where|Go": "Where do you go?", "Where|Bathroom": "Where is the bathroom?", "Why|You|Sad": "Why are you sad?",
        "I|No|Tea|Drink": "I do not drink tea.", "I|Red|Car|Have": "I have a red car.", "I|#5|Book|Have": "I have 5 books.",
        "Your|Mother|Teacher": "Your mother is a teacher.", "Yesterday|I|Upset": "I was upset yesterday.",
        "Yes|I|Happy": "Yes, I am happy.", "Dog": "Dog.", "No": "No.", "#42": "42.", "Thank you": "Thank you.",
    }
    tokens = [[{"w": w[1:], "spelled": True} if w[0] == "#" else {"w": w} for w in c.split("|")] for c in cases]
    got = node(f"import {{sentence}} from '{(WEB / 'sentence.js').as_uri()}'; import fs from 'fs';"
               "console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(sentence)))", tokens)
    assert dict(zip(cases, got)) == cases


@needs_node
def test_text_becomes_signs():
    names = json.loads((WEB / "model" / "meta.json").read_text())["words"]["names"]
    cases = {
        "Good morning, teacher!": "Good morning|Teacher",
        "I am drinking water": "I|-|Drink|Water",
        "She went to the market yesterday": "She|Go|-|-|Market|Yesterday",
        "my t-shirt is big": "M,Y|T-shirt|-|Large",
        "Ravi 21": "R,A,V,I|2,1",
        "b": "B", "i": "I", "7": "7", "the": "T,H,E", "I don't swim": "I|No|Swim", "news": "N,E,W,S", "stories dancing": "S,T,O,R,I,E,S|Dance",
        "José": "J,O,S,E", "नमस्ते": "-", "": "", "<b>hi</b>": "B,H,I|B",
    }
    got = node(f"import {{plan}} from '{(WEB / 'signs.js').as_uri()}'; import fs from 'fs'; const [t, w] = JSON.parse(fs.readFileSync(0));"
               "console.log(JSON.stringify(t.map(x => plan(x, w).map(p => p.signs.map(s => s.sign).join(',') || '-').join('|'))))", [list(cases), names])
    assert dict(zip(cases, got)) == cases


def test_every_sign_has_its_video():
    meta, index = (json.loads((WEB / f).read_text()) for f in ("model/meta.json", "signs/signs.json"))
    for kind in ("words", "letters", "numbers"):
        assert set(index[kind]) == set(meta[kind]["names"]) - {"none"}, kind
        for sign, clip in index[kind].items():
            assert (WEB / "signs" / clip["file"]).stat().st_size > 2000, sign
    used = {c["file"] for kind in index.values() for c in kind.values()}
    assert used == {str(p.relative_to(WEB / "signs")) for p in (WEB / "signs").rglob("*.mp4")}
