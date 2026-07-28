#!/usr/bin/env python3
"""Evaluate a rambling -> concise-message model.

The corrector's metrics do not transfer. Delete-F1 and deletion-only compliance
assume the output is the input minus spans; this task reorders, adds function
words and re-voices meta-narration, so those numbers would be meaningless here.

What matters instead, roughly in order of how badly it hurts the user:

  hallucination      invented a person, deadline or quantity. The user pastes the
                     message without seeing the original, so an invented fact is
                     undetectable at the point it does damage.
  relay preserved    "dile a Carmen que..." must not become "Carmen, ...". Every
                     entity survives that mistake, so only a dedicated check sees
                     it — and it sends the message to the wrong person.
  fact retention     names, numbers and dates the speaker gave that vanished.
  already-tight      a short, clear message must come back essentially unchanged.
                     A model trained on rambling learns to compress everything.
  compression        how terse the rewrites are. Reported, not scored: terser is
                     not better if it costs a fact.

Usage:
    python3 scripts/eval_concise.py --model <id> [--adapter <dir>] --label <name>
"""

import argparse
import json
import statistics
import sys
import time

from concise_invariants import check, compression, relay_preserved, relay_target


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            msgs = d["messages"]
            rows.append({
                "system": next(m["content"] for m in msgs if m["role"] == "system"),
                "raw": next(m["content"] for m in msgs if m["role"] == "user"),
                "ref": next(m["content"] for m in msgs if m["role"] == "assistant"),
                "tag": d.get("tag", ""),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--test", default="dataset_concise/test.jsonl")
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--results", default="eval_concise.json")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    from mlx_lm import load as load_model, stream_generate

    rows = load(args.test)
    model, tok = load_model(args.model, adapter_path=args.adapter)

    def build(system, raw):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": raw}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
        except (TypeError, ValueError):
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def run(system, raw):
        t = time.perf_counter()
        text = ""
        for resp in stream_generate(model, tok, prompt=build(system, raw),
                                    max_tokens=args.max_tokens):
            text += resp.text
        return text.strip(), time.perf_counter() - t

    run(rows[0]["system"], rows[0]["raw"])  # warm up graph compilation

    out = []
    for i, r in enumerate(rows):
        pred, dt = run(r["system"], r["raw"])
        if "</think>" in pred:
            pred = pred.split("</think>")[-1].strip()
        # Pass the reference: raw ASR is often all-lowercase, and proper nouns
        # are detected by capitalisation, so a dropped name is invisible from
        # the input alone. The reference supplies the ground-truth entity set.
        v = check(r["raw"], pred, reference=r["ref"])
        out.append({
            **r, "pred": pred, "latency": dt,
            "hallucinated": v["invented_names"],
            "dropped": v["dropped_names"],
            "relay_ok": relay_preserved(r["raw"], pred),
            "is_relay": bool(relay_target(r["raw"])),
            "ratio": compression(r["raw"], pred),
            "tight": r["tag"].startswith("already_tight"),
        })
        print(f"\r  {i+1}/{len(rows)}", end="", flush=True)
    print()

    n = len(out)
    halluc = [r for r in out if r["hallucinated"]]
    dropped = [r for r in out if r["dropped"]]
    relays = [r for r in out if r["is_relay"]]
    relay_bad = [r for r in relays if not r["relay_ok"]]
    tight = [r for r in out if r["tight"]]
    ramble = [r for r in out if not r["tight"]]
    # A short message coming back within 10% of its length counts as left alone.
    tight_ok = [r for r in tight if 0.9 <= r["ratio"] <= 1.15 and not r["hallucinated"]]
    lat = sorted(r["latency"] for r in out)

    summary = {
        "label": args.label or args.model,
        "model": args.model, "adapter": args.adapter, "n": n,
        "hallucination_rate": len(halluc) / n,
        "dropped_fact_rate": len(dropped) / n,
        "relay_preserved": (len(relays) - len(relay_bad)) / len(relays) if relays else None,
        "relay_n": len(relays),
        "already_tight_ok": len(tight_ok) / len(tight) if tight else None,
        "compression_rambles": statistics.mean(r["ratio"] for r in ramble) if ramble else None,
        "latency_p50_s": lat[len(lat) // 2],
    }

    print(f"\n{'='*62}\n{summary['label']}\n{'='*62}")
    print(f"  hallucinated a fact       : {len(halluc):>3}/{n}  ({summary['hallucination_rate']:.1%})   <- must be 0")
    print(f"  dropped a stated fact     : {len(dropped):>3}/{n}  ({summary['dropped_fact_rate']:.1%})")
    if relays:
        print(f"  relay preserved           : {summary['relay_preserved']:.1%}  (n={len(relays)})   <- wrong recipient if not")
    if tight:
        print(f"  already-tight left alone  : {summary['already_tight_ok']:.1%}  (n={len(tight)})")
    if ramble:
        print(f"  compression on rambles    : {summary['compression_rambles']:.0%}")
    print(f"  latency p50               : {summary['latency_p50_s']:.2f} s")

    problems = halluc + relay_bad + [r for r in dropped if r not in halluc]
    if problems and args.show:
        print(f"\nPROBLEMS ({len(problems)}), first {min(args.show, len(problems))}:")
        for r in problems[:args.show]:
            why = []
            if r["hallucinated"]:
                why.append(f"invented {r['hallucinated']}")
            if r["dropped"]:
                why.append(f"dropped {r['dropped']}")
            if not r["relay_ok"]:
                why.append("re-addressed a relay")
            print(f"\n  [{r['tag']}] {'; '.join(why)}")
            print(f"    IN  : {r['raw'][:110]}")
            print(f"    PRED: {r['pred'][:110]}")
            print(f"    REF : {r['ref'][:110]}")

    try:
        with open(args.results) as f:
            hist = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        hist = []
    hist = [h for h in hist if h["label"] != summary["label"]] + [summary]
    with open(args.results, "w") as f:
        json.dump(hist, f, indent=2)
    print(f"\nAppended to {args.results}")


if __name__ == "__main__":
    main()
