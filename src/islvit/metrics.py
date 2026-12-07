"""Metrics shared by every training and evaluation script."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def topk_acc(logits: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def summary(logits: np.ndarray, y: np.ndarray, num_classes: int | None = None) -> dict:
    pred = logits.argmax(1)
    labels = list(range(num_classes)) if num_classes else None
    return {
        "n": int(len(y)),
        "top1": topk_acc(logits, y, 1),
        "top5": topk_acc(logits, y, 5),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
    }


def video_level(logits: np.ndarray, y: np.ndarray, video_ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Average frame logits per video (log-softmax mean), giving one prediction per video."""
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(video_ids):
        groups[v].append(i)
    vids = sorted(groups)
    vl = np.stack([logp[groups[v]].mean(0) for v in vids])
    vy = np.array([y[groups[v][0]] for v in vids])
    return vl, vy, vids


def per_class(logits: np.ndarray, y: np.ndarray, classes: list[str]) -> list[dict]:
    p, r, f, s = precision_recall_fscore_support(y, logits.argmax(1), labels=list(range(len(classes))),
                                                 zero_division=0)
    return [{"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
             "support": int(s[i])} for i, c in enumerate(classes)]


def confused_pairs(logits: np.ndarray, y: np.ndarray, classes: list[str], top: int = 10) -> list[dict]:
    cm = confusion_matrix(y, logits.argmax(1), labels=list(range(len(classes))))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm, axis=None)[:top]
    out = []
    for f in flat:
        i, j = np.unravel_index(f, cm.shape)
        if cm[i, j] == 0:
            break
        out.append({"true": classes[i], "predicted": classes[j], "count": int(cm[i, j])})
    return out


def plot_confusion(logits: np.ndarray, y: np.ndarray, classes: list[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y, logits.argmax(1), labels=list(range(len(classes))), normalize="true")
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.22), max(6, n * 0.22)))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    short = [c.split("/")[-1] for c in classes]
    ax.set_xticks(range(n), short, rotation=90, fontsize=6)
    ax.set_yticks(range(n), short, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
