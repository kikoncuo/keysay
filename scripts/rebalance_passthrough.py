#!/usr/bin/env python3
"""Rebuild the training splits with a realistic share of passthrough examples.

Real dictation is mostly fluent. Training almost exclusively on examples that
need editing teaches the model that something must always be removed, so it
over-deletes on clean speech. This tops up the splits with clean utterances
(see passthrough_examples.py) until passthrough reaches --target.

Usage:
    python3 scripts/rebalance_passthrough.py --source dataset_v2 --output dataset_v3
"""

import argparse
import json
import os
import random

from label_invariants import is_deletion_only, tokens
from passthrough_examples import all_examples

SYSTEM_PROMPT = """You clean speech-to-text transcriptions into ready-to-send chat messages.

Remove self-corrections (keep only the final version). Remove filler words.
Never rephrase. Never add words. Keep the original language."""


def read(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                msgs = json.loads(line)["messages"]
                rows.append((
                    next(m["content"] for m in msgs if m["role"] == "user"),
                    next(m["content"] for m in msgs if m["role"] == "assistant"),
                ))
    return rows


def write(path, pairs):
    with open(path, "w") as f:
        for raw, clean in pairs:
            f.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": raw},
                {"role": "assistant", "content": clean},
            ]}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="dataset_v2")
    ap.add_argument("--output", default="dataset_v3")
    ap.add_argument("--target", type=float, default=0.5, help="Desired passthrough share")
    ap.add_argument("--holdout", type=int, default=40,
                    help="Clean utterances reserved for passthrough_test.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    splits = {s: read(os.path.join(args.source, f"{s}.jsonl")) for s in ("train", "valid", "test")}

    new = [(s, s) for s in all_examples()]
    # Never let a topped-up example collide with one already in the corpus, or
    # a test sentence would leak into train.
    existing = {" ".join(tokens(raw)) for v in splits.values() for raw, _ in v}
    new = [p for p in new if " ".join(tokens(p[0])) not in existing]
    rng.shuffle(new)

    for raw, clean in new:
        assert is_deletion_only(raw, clean), raw

    # test.jsonl is copied through untouched so the edit-case metrics stay
    # comparable with every earlier phase. Over-deletion on clean speech is
    # measured on its own held-out set instead of by diluting the test split.
    holdout = new[:args.holdout]
    pool = new[args.holdout:]

    trainable = len(splits["train"]) + len(splits["valid"])
    have = sum(
        1 for s in ("train", "valid") for raw, clean in splits[s] if tokens(raw) == tokens(clean)
    )
    # (have + k) / (trainable + k) = target  ->  k = (target*trainable - have) / (1 - target)
    need = max(0, round((args.target * trainable - have) / (1 - args.target)))
    if need > len(pool):
        print(f"WARNING: want {need} passthrough examples but only {len(pool)} available "
              f"after holdout; capping. Resulting share will be below --target.")
        need = len(pool)
    print(f"train+valid={trainable}  passthrough={have} ({have/trainable:.0%})  "
          f"holdout={len(holdout)}  adding={need}")

    valid_share = len(splits["valid"]) / trainable
    n_valid = round(need * valid_share)
    splits["valid"].extend(pool[:n_valid])
    splits["train"].extend(pool[n_valid:need])

    os.makedirs(args.output, exist_ok=True)
    for split in ("train", "valid", "test"):
        pairs = splits[split]
        if split != "test":
            rng.shuffle(pairs)
        write(os.path.join(args.output, f"{split}.jsonl"), pairs)
        pt = sum(1 for raw, clean in pairs if tokens(raw) == tokens(clean))
        note = "  (copied unchanged)" if split == "test" else ""
        print(f"  {args.output}/{split}.jsonl: {len(pairs)} pairs, {pt} passthrough ({pt/len(pairs):.0%}){note}")

    write(os.path.join(args.output, "passthrough_test.jsonl"), holdout)
    print(f"  {args.output}/passthrough_test.jsonl: {len(holdout)} held-out clean utterances")


if __name__ == "__main__":
    main()
