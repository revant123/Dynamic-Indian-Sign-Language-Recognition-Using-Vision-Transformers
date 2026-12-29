"""Gather every run's results.json into one table (Markdown, CSV and LaTeX).

    python -m islvit.collect_results --runs runs --out results

Writes results/results.md, results/results.csv and results/results_table.tex,
which the paper includes directly, so numbers in the paper always come from
actual runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _row(path: Path) -> dict | None:
    r = json.loads(path.read_text())
    run = str(path.parent)
    if "head" in r:  # temporal stage
        t = r["test"]
        stage = "fusion" if r["head"] == "fusion" else "pose" if r["head"].startswith("pose") else "temporal"
        return {"run": run, "stage": stage, "model": r["head"], "frames": r["frames"],
                "split": "video", "test_top1": t["top1"], "test_top5": t["top5"],
                "test_macro_f1": t["macro_f1"], "val_top1": r["val"]["top1"]}
    if "split" in r:  # frame stage
        t = r["test"]
        return {"run": run, "stage": "frame", "model": r["model"], "frames": None, "split": r["split"],
                "params_M": round(r["params"] / 1e6, 1),
                "test_frame_top1": t["frame"]["top1"],
                "test_top1": t["video_meanpool"]["top1"], "test_top5": t["video_meanpool"]["top5"],
                "test_macro_f1": t["video_meanpool"]["macro_f1"],
                "val_top1": r["val"]["video_meanpool"]["top1"]}
    return None


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    rows = [r for p in sorted(Path(a.runs).rglob("results.json")) if (r := _row(p))]
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("[collect] no results.json files found")
        return df
    df.to_csv(out / "results.csv", index=False)
    pct = df.copy()
    for c in [c for c in pct.columns if c.startswith(("test_", "val_"))]:
        pct[c] = (pct[c] * 100).round(2)
    (out / "results.md").write_text(pct.to_markdown(index=False) if hasattr(pct, "to_markdown") else pct.to_string())
    cols = [c for c in ["run", "stage", "model", "frames", "split", "test_frame_top1", "test_top1",
                        "test_top5", "test_macro_f1"] if c in pct]
    (out / "results_table.tex").write_text(pct[cols].to_latex(index=False, na_rep="--", float_format="%.2f"))
    print(pct[cols].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
