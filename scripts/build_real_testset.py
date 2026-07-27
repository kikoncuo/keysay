#!/usr/bin/env python3
"""Validate the hand-authored real labels and emit a test set from them.

Checks that every label is deletion-only, that the labels cover the captured
history exactly, and that no utterance is labelled twice. Then writes a jsonl
test split in the same shape as dataset_v4 so eval_corrector.py can run on it.

Usage:
    python3 scripts/build_real_testset.py --check
    python3 scripts/build_real_testset.py --output dataset_real/test.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from label_invariants import is_deletion_only, tokens  # noqa: E402
from real_labels import LABELS  # noqa: E402

HISTORY = os.path.expanduser("~/Library/Application Support/keysay/history.json")
SYSTEM_PROMPT = """You clean speech-to-text transcriptions into ready-to-send chat messages.

Remove self-corrections (keep only the final version). Remove filler words.
Never rephrase. Never add words. Keep the original language."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="dataset_real/test.jsonl")
    ap.add_argument("--check", action="store_true", help="Validate and report only")
    args = ap.parse_args()

    problems = []

    # 1. No duplicate raw utterances.
    keys = [" ".join(tokens(raw)) for raw, _, _ in LABELS]
    dupes = {k for k in keys if keys.count(k) > 1 and k}
    for d in dupes:
        problems.append(f"duplicate raw utterance: {d[:70]}")

    # 2. Every edit must be reachable by deletion alone.
    for raw, status, out in LABELS:
        if status == "edit" and not is_deletion_only(raw, out):
            problems.append(f"edit is not deletion-only: {raw[:70]}")
        if status == "edit" and tokens(raw) == tokens(out):
            problems.append(f"edit changes nothing, should be 'keep': {raw[:70]}")
        if status == "keep" and out:
            problems.append(f"keep should have empty output: {raw[:70]}")

    # 3. Labels must cover exactly what was captured.
    if os.path.exists(HISTORY):
        hist = json.load(open(HISTORY))
        seen, uniq = set(), []
        for e in hist:
            t = (e.get("text") or "").strip()
            k = " ".join(tokens(t))
            if t and k not in seen:
                seen.add(k)
                uniq.append(t)
        labelled = set(keys)
        missing = [t for t in uniq if " ".join(tokens(t)) not in labelled]
        extra = labelled - {" ".join(tokens(t)) for t in uniq}
        for t in missing:
            problems.append(f"captured but unlabelled: {t[:70]}")
        for t in list(extra)[:5]:
            problems.append(f"labelled but not in history: {t[:70]}")

    counts = {s: sum(1 for _, st, _ in LABELS if st == s) for s in ("keep", "edit", "ask", "drop")}
    usable = counts["keep"] + counts["edit"]
    print(f"labels: {len(LABELS)}")
    for s in ("keep", "edit", "ask", "drop"):
        print(f"  {s:5} : {counts[s]:>3}")
    print(f"\nusable as test data now : {usable}"
          f"  ({counts['keep']} passthrough / {counts['edit']} edits, "
          f"{counts['edit']/usable:.0%} edit rate)")
    print(f"blocked on your call    : {counts['ask']}")

    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("\nAll labels valid: deletion-only, no duplicates, history fully covered.")

    if args.check:
        return

    pairs = [(raw, raw if st == "keep" else out) for raw, st, out in LABELS if st in ("keep", "edit")]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        for raw, clean in pairs:
            f.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": raw},
                {"role": "assistant", "content": clean},
            ]}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()
