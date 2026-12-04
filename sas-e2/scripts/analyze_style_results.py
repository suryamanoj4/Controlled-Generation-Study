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


def paired_delta(rows: list[dict], a: str, b: str) -> dict | None:
    """Per-prompt paired difference a-b when per-row style scores are present."""
    by_a = {r["prompt"]: r["style_score"] for r in rows
            if r["condition"] == a and "style_score" in r}
    by_b = {r["prompt"]: r["style_score"] for r in rows
            if r["condition"] == b and "style_score" in r}
    keys = sorted(set(by_a) & set(by_b))
    if not keys:
        return None
    d = np.array([by_a[k] - by_b[k] for k in keys], dtype=float)
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "wins": int((d > 0).sum()), "n": len(d)}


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
    for a in ("plus_a2", "plus_a4", "plus_a8", "prompting"):
        d = paired_delta(rows, a, "random_s0_a2")
        if d:
            print(f"\nPaired {a} - random_s0_a2: {d['mean']:+.3f} "
                  f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}], "
                  f"{d['wins']}/{d['n']} prompts positive")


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
