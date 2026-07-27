#!/usr/bin/env python3
"""Audit transcription-cleaner training data for label noise.

Reports the deletion-only violation rate (the invariant the corrector's system
prompt promises), the passthrough share, and punctuation/casing artifacts.
Exits non-zero if any pair violates the deletion-only invariant, so it can gate
a training run.

Usage:
    python3 scripts/audit_dataset.py dataset_v2/train.jsonl
    python3 scripts/audit_dataset.py training_data_v2.json dataset_v2/*.jsonl
"""

import argparse
import json
import os
import re
import sys

from label_invariants import tokens, violations


def load_pairs(path: str) -> list[tuple[str, str]]:
    """Read (raw, cleaned) pairs from either .jsonl chat format or .json list."""
    if path.endswith(".jsonl"):
        pairs = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                user = next(m["content"] for m in msgs if m["role"] == "user")
                assistant = next(m["content"] for m in msgs if m["role"] == "assistant")
                pairs.append((user, assistant))
        return pairs

    with open(path) as f:
        data = json.load(f)
    return [(ex["input"], ex["output"]) for ex in data]


def audit(path: str) -> int:
    pairs = load_pairs(path)
    n = len(pairs)
    if n == 0:
        print(f"{path}: empty")
        return 0

    bad = violations(pairs)
    passthrough = sum(1 for raw, clean in pairs if raw.strip() == clean.strip())
    dropped_term = sum(
        1 for raw, clean in pairs
        if raw.strip()[-1:] in ".!?" and clean.strip()[-1:] not in ".!?"
    )
    lowercase_after_stop = sum(
        1 for _, clean in pairs if re.search(r"[.!?]\s+[a-záéíóúñ]", clean)
    )
    lengths = sorted(len(tokens(raw)) for raw, _ in pairs)

    def pct(k: int) -> str:
        return f"{k:>4} ({100 * k / n:>3.0f}%)"

    print(f"\n### {path}  —  {n} pairs")
    print(f"  deletion-only violations : {pct(len(bad))}   <- must be 0")
    print(f"  passthrough (no edit)    : {pct(passthrough)}   <- aim ~50%, real speech is mostly clean")
    print(f"  dropped terminal punct.  : {pct(dropped_term)}")
    print(f"  lowercase after sentence : {pct(lowercase_after_stop)}")
    print(f"  input words: median={lengths[n // 2]} p90={lengths[int(n * 0.9)]} max={lengths[-1]}")

    for i, raw, clean, reason in bad:
        print(f"\n  [{i}] {reason}")
        print(f"    IN : {raw}")
        print(f"    OUT: {clean}")

    return len(bad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help=".json or .jsonl dataset files")
    args = parser.parse_args()

    total = 0
    for path in args.paths:
        if not os.path.exists(path):
            print(f"{path}: not found", file=sys.stderr)
            continue
        total += audit(path)

    print()
    if total:
        print(f"FAIL: {total} deletion-only violations across {len(args.paths)} file(s).")
        sys.exit(1)
    print("PASS: every label is reachable by deletion alone.")


if __name__ == "__main__":
    main()
