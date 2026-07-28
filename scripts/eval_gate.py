#!/usr/bin/env python3
"""Evaluate the regex pre-filter that decides whether to run the correction model.

Two numbers matter, and they are not symmetric:

  recall on needs-edit  — a miss ships an uncorrected disfluency to the user.
                          This is the number that must stay near 100%.
  skip rate on clean    — how many fluent utterances avoid a model call.
                          This is the latency saving. A false positive here
                          costs one no-op model call, nothing worse.

Usage:
    python3 scripts/eval_gate.py dataset_v3/*.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from keysay.llm.gate import needs_correction  # noqa: E402
from label_invariants import tokens  # noqa: E402


def load(path):
    pairs = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            msgs = json.loads(line)["messages"]
            pairs.append((
                next(m["content"] for m in msgs if m["role"] == "user"),
                next(m["content"] for m in msgs if m["role"] == "assistant"),
            ))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--show-misses", type=int, default=10)
    args = ap.parse_args()

    pairs = [p for path in args.paths for p in load(path)]
    needs = [(r, c) for r, c in pairs if tokens(r) != tokens(c)]
    clean = [(r, c) for r, c in pairs if tokens(r) == tokens(c)]

    missed = [(r, c) for r, c in needs if not needs_correction(r)]
    fired = [(r, c) for r, c in clean if needs_correction(r)]
    skipped = len(clean) - len(fired)

    print(f"corpus n={len(pairs)}  needs-edit={len(needs)}  clean={len(clean)}\n")
    print(f"  recall on needs-edit : {1 - len(missed)/len(needs):>6.1%}  "
          f"({len(missed)} disfluencies shipped uncorrected)")
    print(f"  skip rate on clean   : {skipped/len(clean):>6.1%}  "
          f"({skipped}/{len(clean)} clean utterances skip the model)")
    print(f"  model calls avoided  : {skipped/len(pairs):>6.1%}  of all utterances")

    if missed and args.show_misses:
        print(f"\nMISSES — these regress quality, unlike false positives:")
        for r, c in missed[:args.show_misses]:
            print(f"  RAW : {r[:110]}")
            print(f"  REF : {c[:110]}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
