#!/usr/bin/env python3
"""Summarize one or more style_study result directories.

Usage:
  python3 scripts/analyze_style_results.py artifacts/style/en artifacts/style/en_l18
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_results(path: Path) -> dict:
    return json.loads((path / "results.json").read_text())


def load_generations(path: Path) -> list[dict]:
    p = path / "generations.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def paired_delta(rows: list[dict], a: str, b: str | list[str],
                 reduce: str = "mean") -> dict | None:
    """Per-prompt paired difference a-b when per-row style scores are present.

    If b is a list, reduce the matching conditions per prompt with mean or max.
    """
    by_a = {r["prompt"]: r["style_score"] for r in rows
            if r["condition"] == a and "style_score" in r}
    if isinstance(b, str):
        by_b = {r["prompt"]: r["style_score"] for r in rows
                if r["condition"] == b and "style_score" in r}
    else:
        grouped: dict[str, list[float]] = {}
        for r in rows:
            if r["condition"] in b and "style_score" in r:
                grouped.setdefault(r["prompt"], []).append(r["style_score"])
        fn = np.max if reduce == "max" else np.mean
        by_b = {k: float(fn(v)) for k, v in grouped.items()}
    keys = sorted(set(by_a) & set(by_b))
    if not keys:
        return None
    d = np.array([by_a[k] - by_b[k] for k in keys], dtype=float)
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "wins": int((d > 0).sum()), "n": len(d)}


def fmt_delta(name: str, d: dict | None) -> str | None:
    if not d:
        return None
    return (f"Paired {name}: {d['mean']:+.3f} "
            f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}], "
            f"{d['wins']}/{d['n']} prompts positive")


def summarize(path: Path) -> None:
    data = load_results(path)
    rows = load_generations(path)
    print(f"\n## {path}")
    print(f"- style: {data['style']}")
    print(f"- layer: {data['layer']} | classifier AUROC: {data['classifier']['auroc']:.3f}")
    print(f"- baseline style: {data['baseline_style']:.3f} | "
          f"random max: {data['random_max']:.3f} | plus max: {data['plus_max']:.3f} | "
          f"random-null pass: {data['pass_random']}")
    print(f"- prompting delta: {data['prompting_vs_baseline']:+.3f}")
    print()
    print("| condition | style mean | rep4 | words | empty | marker/1k |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, m in data["conditions"].items():
        print(f"| {name} | {m['style_mean']:.3f} | {m.get('rep4_mean', float('nan')):.3f} | "
              f"{m['word_mean']:.1f} | {m['empty_rate']:.2f} | "
              f"{m.get('marker_per_1k', float('nan')):.2f} |")

    random_names = sorted({r["condition"] for r in rows
                           if r["condition"].startswith("random")})
    print()
    for a in ("plus_a2", "plus_a4", "plus_a8"):
        if not any(r["condition"] == a for r in rows):
            continue
        for line in (
            fmt_delta(f"{a} - baseline", paired_delta(rows, a, "baseline")),
            fmt_delta(f"{a} - random mean", paired_delta(rows, a, random_names, "mean")),
            fmt_delta(f"{a} - random max", paired_delta(rows, a, random_names, "max")),
        ):
            if line:
                print(line)
    line = fmt_delta("prompting - baseline", paired_delta(rows, "prompting", "baseline"))
    if line:
        print(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.dirs:
        if (path / "results.json").is_file():
            summarize(path)
        else:
            print(f"missing {path / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
