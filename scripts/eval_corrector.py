#!/usr/bin/env python3
"""Evaluate a transcription-cleaner model on quality and latency.

Quality is scored as a per-word deletion decision rather than string equality:
for each word of the raw input the model either keeps or deletes it, so the
useful numbers are precision/recall on the deletions. Exact match alone hides
the two failure modes that matter — deleting words that should have stayed
(over-deletion, the trust killer) and leaving disfluencies in (under-deletion).

Also reports how often the model's own output violates the deletion-only
invariant, i.e. how often it rephrases at inference despite being told not to.

Usage:
    python3 scripts/eval_corrector.py --model Enriqueag26/keysay-transcription-cleaner-0.8B-8bit
    python3 scripts/eval_corrector.py --model mlx-community/Qwen3.5-0.8B-8bit \
        --adapter transcription-cleaner-lora-v3 --label "P2 repaired labels"
"""

import argparse
import json
import statistics
import sys
import time

from label_invariants import is_deletion_only, tokens

SYSTEM_PROMPT = """You clean speech-to-text transcriptions into ready-to-send chat messages.

Remove self-corrections (keep only the final version). Remove filler words.
Never rephrase. Never add words. Keep the original language."""


def load_split(path):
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


def kept_mask(raw_toks, out_toks):
    """Which raw-token indices survive into `out_toks`, via LCS alignment.

    LCS rather than greedy matching so that a model output which reorders or
    invents words still aligns sensibly instead of collapsing to nothing.
    Returns (mask over raw tokens, count of output tokens with no source).
    """
    n, m = len(raw_toks), len(out_toks)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = (
                dp[i + 1][j + 1] + 1
                if raw_toks[i] == out_toks[j]
                else max(dp[i + 1][j], dp[i][j + 1])
            )
    mask = [False] * n
    i = j = 0
    matched = 0
    while i < n and j < m:
        if raw_toks[i] == out_toks[j]:
            mask[i] = True
            matched += 1
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return mask, m - matched


def score(raw, reference, prediction):
    raw_toks = tokens(raw)
    ref_mask, _ = kept_mask(raw_toks, tokens(reference))
    pred_mask, hallucinated = kept_mask(raw_toks, tokens(prediction))
    # Word-identical but differing in case/punctuation. The invariant exempts
    # these (deleting a leading filler re-capitalises the next word), so they
    # must be counted separately from genuine word errors.
    same_words = tokens(prediction) == tokens(reference)

    tp = sum(1 for r, p in zip(ref_mask, pred_mask) if not r and not p)
    fp = sum(1 for r, p in zip(ref_mask, pred_mask) if r and not p)      # over-deletion
    fn = sum(1 for r, p in zip(ref_mask, pred_mask) if not r and p)      # under-deletion
    return {
        "exact": prediction.strip() == reference.strip(),
        "same_words": same_words,
        "casing_only_error": same_words and prediction.strip() != reference.strip(),
        "deletion_only": is_deletion_only(raw, prediction),
        "tp": tp,
        "over_deleted": fp,
        "under_deleted": fn,
        "hallucinated": hallucinated,
        "raw_words": len(raw_toks),
        "is_passthrough": tokens(raw) == tokens(reference),
        "left_alone": tokens(raw) == tokens(prediction),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (unfused eval)")
    ap.add_argument("--test", default="dataset_v2/test.jsonl")
    ap.add_argument("--label", default=None, help="Name for this run in the results file")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--results", default="eval_results.json")
    ap.add_argument("--show-errors", type=int, default=8)
    args = ap.parse_args()

    from mlx_lm import load, stream_generate

    pairs = load_split(args.test)
    print(f"Loading {args.model}" + (f" + {args.adapter}" if args.adapter else "") + " ...")
    t0 = time.perf_counter()
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    load_s = time.perf_counter() - t0

    def build_prompt(raw):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": raw}]
        # enable_thinking is a Qwen-ism that some templates reject outright.
        # Falling back keeps the harness usable across model families instead
        # of silently producing an out-of-distribution prompt.
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except (TypeError, ValueError):
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )

    def run(raw):
        prompt = build_prompt(raw)
        t = time.perf_counter()
        text, n_gen = "", 0
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens):
            text += resp.text
            n_gen += 1
        return text.strip(), n_gen, time.perf_counter() - t

    # Warm up: first generation pays graph-compilation cost that is not
    # representative of steady-state latency.
    run(pairs[0][0])

    rows, latencies, gen_tokens = [], [], []
    for i, (raw, ref) in enumerate(pairs):
        pred, n_gen, dt = run(raw)
        if "</think>" in pred:
            pred = pred.split("</think>")[-1].strip()
        rows.append({**score(raw, ref, pred), "raw": raw, "ref": ref, "pred": pred, "latency_s": dt})
        latencies.append(dt)
        gen_tokens.append(n_gen)
        print(f"\r  {i+1}/{len(pairs)}", end="", flush=True)
    print()

    n = len(rows)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["over_deleted"] for r in rows)
    fn = sum(r["under_deleted"] for r in rows)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    pt = [r for r in rows if r["is_passthrough"]]
    ed = [r for r in rows if not r["is_passthrough"]]
    lat = sorted(latencies)

    summary = {
        "label": args.label or args.model,
        "model": args.model,
        "adapter": args.adapter,
        "n": n,
        "exact_match": sum(r["exact"] for r in rows) / n,
        "word_match": sum(r["same_words"] for r in rows) / n,
        "casing_only_errors": sum(r["casing_only_error"] for r in rows),
        "deletion_only_rate": sum(r["deletion_only"] for r in rows) / n,
        "delete_precision": prec,
        "delete_recall": rec,
        "delete_f1": f1,
        "over_deleted_words": fp,
        "under_deleted_words": fn,
        "hallucinated_words": sum(r["hallucinated"] for r in rows),
        "passthrough_n": len(pt),
        "passthrough_left_alone": (sum(r["left_alone"] for r in pt) / len(pt)) if pt else None,
        "edit_n": len(ed),
        "edit_exact_match": (sum(r["exact"] for r in ed) / len(ed)) if ed else None,
        "load_s": load_s,
        "latency_p50_s": lat[len(lat) // 2],
        "latency_p90_s": lat[int(len(lat) * 0.9)],
        "latency_mean_s": statistics.mean(lat),
        "gen_tokens_mean": statistics.mean(gen_tokens),
        "tokens_per_s": sum(gen_tokens) / sum(latencies),
    }

    print(f"\n{'='*62}\n{summary['label']}\n{'='*62}")
    print("QUALITY")
    print(f"  exact match                : {summary['exact_match']:.1%}")
    print(f"  word match (case-insens.)  : {summary['word_match']:.1%}   ({summary['casing_only_errors']} casing-only errors)")
    print(f"  deletion-only at inference : {summary['deletion_only_rate']:.1%}   <- rephrase rate = 1 - this")
    print(f"  delete precision           : {prec:.1%}   ({fp} words wrongly removed)")
    print(f"  delete recall              : {rec:.1%}   ({fn} disfluencies missed)")
    print(f"  delete F1                  : {f1:.1%}")
    print(f"  hallucinated words         : {summary['hallucinated_words']}")
    if pt:
        print(f"  passthrough left alone     : {summary['passthrough_left_alone']:.1%}  (n={len(pt)})")
    if ed:
        print(f"  edit-case exact match      : {summary['edit_exact_match']:.1%}  (n={len(ed)})")
    print("LATENCY")
    print(f"  load                       : {load_s:.1f} s")
    print(f"  p50 / p90                  : {summary['latency_p50_s']:.2f} s / {summary['latency_p90_s']:.2f} s")
    print(f"  mean gen tokens            : {summary['gen_tokens_mean']:.1f}")
    print(f"  throughput                 : {summary['tokens_per_s']:.1f} tok/s")

    # Split by language. A model can look fine overall while being much weaker
    # in one language, which matters here because usage is roughly half Spanish.
    import re as _re
    def _metrics(subset):
        if not subset:
            return None
        t = sum(r["tp"] for r in subset)
        f_p = sum(r["over_deleted"] for r in subset)
        f_n = sum(r["under_deleted"] for r in subset)
        p = t / (t + f_p) if t + f_p else 1.0
        rc = t / (t + f_n) if t + f_n else 1.0
        return {
            "n": len(subset),
            "exact": sum(r["exact"] for r in subset) / len(subset),
            "word": sum(r["same_words"] for r in subset) / len(subset),
            "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
            "precision": p, "recall": rc,
            "over": f_p, "under": f_n,
        }

    es = _metrics([r for r in rows if _re.search(r"[áéíóúñ¿¡]", r["raw"])])
    en = _metrics([r for r in rows if not _re.search(r"[áéíóúñ¿¡]", r["raw"])])
    summary["by_language"] = {"es": es, "en": en}
    print("BY LANGUAGE")
    for tag, m in (("Spanish", es), ("other/English", en)):
        if m:
            print(f"  {tag:14} n={m['n']:>3}  exact={m['exact']:.1%}  words={m['word']:.1%}  "
                  f"F1={m['f1']:.1%}  P={m['precision']:.1%}  R={m['recall']:.1%}")

    worst = [r for r in rows if not r["exact"]]
    if worst and args.show_errors:
        print(f"\nFAILURES ({len(worst)}/{n}), first {min(args.show_errors, len(worst))}:")
        for r in worst[:args.show_errors]:
            flag = "" if r["deletion_only"] else "  [REPHRASED]"
            print(f"  RAW : {r['raw'][:95]}")
            print(f"  REF : {r['ref'][:95]}")
            print(f"  PRED: {r['pred'][:95]}{flag}")
            print()

    try:
        with open(args.results) as f:
            history = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        history = []
    history = [h for h in history if h["label"] != summary["label"]] + [summary]
    with open(args.results, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Appended to {args.results}")


if __name__ == "__main__":
    main()
