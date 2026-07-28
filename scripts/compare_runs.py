#!/usr/bin/env python3
"""Render eval_results.json as a comparison table across phases.

Also prints a Wilson confidence interval on exact match, because the test set
is small enough that most differences between runs are not resolvable and a
bare table invites reading noise as improvement.

Usage:
    python3 scripts/compare_runs.py
    python3 scripts/compare_runs.py --results eval_results.json --markdown
"""

import argparse
import json
import math


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval_results.json")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    with open(args.results) as f:
        runs = json.load(f)

    cols = [
        ("label", "run", 34, str),
        ("exact_match", "exact", 7, "pct"),
        ("word_match", "words", 7, "pct"),
        ("deletion_only_rate", "del-only", 9, "pct"),
        ("delete_f1", "del F1", 7, "pct"),
        ("over_deleted_words", "over", 5, int),
        ("under_deleted_words", "under", 6, int),
        ("latency_p50_s", "p50 s", 7, "f2"),
    ]

    def fmt(v, kind):
        if v is None:
            return "-"
        if kind == "pct":
            return f"{v:.1%}"
        if kind == "f2":
            return f"{v:.2f}"
        return str(v)

    sep = " | " if args.markdown else "  "
    header = sep.join(f"{h:<{w}}" if k == "label" else f"{h:>{w}}"
                      for k, h, w, _ in cols)
    print(("| " if args.markdown else "") + header)
    if args.markdown:
        print("|" + "|".join("-" * (w + 2) for _, _, w, _ in cols) + "|")
    else:
        print("-" * len(header))

    for r in runs:
        cells = []
        for key, _, w, kind in cols:
            v = fmt(r.get(key), kind)
            cells.append(f"{v:<{w}}" if key == "label" else f"{v:>{w}}")
        print(("| " if args.markdown else "") + sep.join(cells))

    print()
    for r in runs:
        n = r["n"]
        k = round(r["exact_match"] * n)
        lo, hi = wilson(k, n)
        print(f"  {r['label']:<34} exact {k}/{n}  95% CI [{lo:.0%}, {hi:.0%}]")

    ns = {r["n"] for r in runs}
    if len(ns) == 1 and ns.pop() < 100:
        print(f"\n  NOTE: n={runs[0]['n']}. One example moves exact match by "
              f"{1/runs[0]['n']:.1%}. Differences smaller than the CI width "
              f"are not resolvable on this test set.")


if __name__ == "__main__":
    main()
