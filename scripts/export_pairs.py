#!/usr/bin/env python3
"""Turn captured real dictations into corrector training/eval data.

Reads the append-only capture log written by keysay.history.append_correction_pair
and emits reviewed pairs in the same JSON shape as training_data_*.json.

Real pairs are the scarcest input to improving this model: 26 synthetic test
examples give a 29-point confidence interval, so no amount of retuning on
synthetic data is measurable. These are also the only examples that carry the
user's own accent, vocabulary and ASR error distribution.

The model's own output is a *proposal*, not a label. Anything it changed needs
a human decision, so --review walks those interactively. Gated-skip pairs are
genuine passthrough examples and are accepted automatically.

Usage:
    python3 scripts/export_pairs.py --stats
    python3 scripts/export_pairs.py --review --output real_pairs.json
    python3 scripts/export_pairs.py --auto-passthrough --output real_pairs.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from label_invariants import is_deletion_only, tokens  # noqa: E402

DEFAULT_LOG = os.path.expanduser(
    "~/Library/Application Support/keysay/correction_pairs.jsonl"
)


def load_log(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--output", default="real_pairs.json")
    ap.add_argument("--stats", action="store_true", help="Report and exit")
    ap.add_argument("--review", action="store_true",
                    help="Confirm each pair the model changed")
    ap.add_argument("--auto-passthrough", action="store_true",
                    help="Accept unchanged pairs without review (skips edited ones)")
    args = ap.parse_args()

    rows = load_log(args.log)
    if not rows:
        print(f"No pairs captured yet at {args.log}")
        print("Dictate with the 'Clean utterances' preset enabled to start collecting.")
        return

    # Deduplicate on the raw text: repeated identical dictations add no signal.
    seen, uniq = set(), []
    for r in rows:
        key = " ".join(tokens(r["raw"]))
        if key and key not in seen:
            seen.add(key)
            uniq.append(r)

    gated = [r for r in uniq if r.get("gated")]
    unchanged = [r for r in uniq if not r.get("gated") and tokens(r["raw"]) == tokens(r["cleaned"])]
    edited = [r for r in uniq if not r.get("gated") and tokens(r["raw"]) != tokens(r["cleaned"])]
    violating = [r for r in edited if not is_deletion_only(r["raw"], r["cleaned"])]

    print(f"captured {len(rows)} pairs, {len(uniq)} unique")
    print(f"  gated (model skipped, clean)   : {len(gated):>4}  -> passthrough examples")
    print(f"  model ran, no change           : {len(unchanged):>4}  -> passthrough examples")
    print(f"  model edited                   : {len(edited):>4}  -> need review")
    print(f"    of which not deletion-only   : {len(violating):>4}  <- model rephrased; always wrong")
    if args.stats:
        for r in violating[:5]:
            print(f"\n  REPHRASED  RAW: {r['raw'][:90]}")
            print(f"             OUT: {r['cleaned'][:90]}")
        return

    accepted = [{"input": r["raw"], "output": r["raw"]} for r in gated + unchanged]

    if args.review:
        print(f"\nReviewing {len(edited)} edited pairs. "
              "[y] accept  [n] reject  [p] make passthrough  [q] stop\n")
        for i, r in enumerate(edited, 1):
            flag = "" if is_deletion_only(r["raw"], r["cleaned"]) else "   [REPHRASED - reject]"
            print(f"[{i}/{len(edited)}]{flag}")
            print(f"  RAW : {r['raw']}")
            print(f"  OUT : {r['cleaned']}")
            try:
                choice = input("  > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nstopped")
                break
            if choice == "q":
                break
            if choice == "y" and is_deletion_only(r["raw"], r["cleaned"]):
                accepted.append({"input": r["raw"], "output": r["cleaned"]})
            elif choice == "p":
                accepted.append({"input": r["raw"], "output": r["raw"]})
            print()
    elif not args.auto_passthrough:
        print("\nPass --review to decide on edited pairs, or --auto-passthrough "
              "to export only the unedited ones.")
        return

    bad = [p for p in accepted if not is_deletion_only(p["input"], p["output"])]
    if bad:
        print(f"ERROR: {len(bad)} accepted pairs violate the deletion-only invariant.")
        sys.exit(1)

    with open(args.output, "w") as f:
        json.dump(accepted, f, indent=2, ensure_ascii=False)
    pt = sum(1 for p in accepted if tokens(p["input"]) == tokens(p["output"]))
    print(f"\nWrote {len(accepted)} pairs to {args.output} "
          f"({pt} passthrough, {len(accepted)-pt} edits)")
    print("Merge into a dataset with scripts/format_dataset.py, then audit_dataset.py.")


if __name__ == "__main__":
    main()
