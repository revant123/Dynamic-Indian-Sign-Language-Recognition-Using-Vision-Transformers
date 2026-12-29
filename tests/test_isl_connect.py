"""ISL-Connect clips: signers must not cross splits, and only the raised-hands part of a video is kept."""
import numpy as np

from islvit.data.isl_connect import choose, signed_part


def test_choose_keeps_signers_apart_and_maps_words():
    files = [f"user{u:03d}/{w}__session1__clip{c:03d}.mp4" for u in range(1, 16) for w in ("Goodmorning", "Big", "Large", "Dog", "You", "Zebra") for c in range(6)]
    d = choose(files, {"Good Morning": 0, "big large": 1, "Dog": 2, "you (plural)": 3})
    assert set(d.label) == {"Good Morning", "big large", "Dog"}
    users = d.assign(user=d.video_id.str[5:12]).groupby("split").user.agg(set)
    assert not (users["train"] & users["test"] or users["train"] & users["val"] or users["val"] & users["test"])
    assert d.groupby([d.video_id.str[5:12], "label"]).size().max() == 4


def test_signed_part_drops_pauses():
    kps = np.zeros((60, 75, 3), np.float32)
    kps[:, 11], kps[:, 12] = (0.6, 0.3, 1), (0.4, 0.3, 1)
    kps[:, 54] = (0.4, 0.9, 1)                 # hand resting
    kps[20:40, 54, 1] = 0.4                    # hand raised
    kps[:, 0, 0] = np.arange(60)               # frame number
    got = signed_part(np.arange(60) / 10, kps)
    assert len(got) == 16 and got[0, 0, 0] == 17 and got[-1, 0, 0] == 42
    kps[:, 54, 1] = 0.9
    assert signed_part(np.arange(60) / 10, kps) is None
