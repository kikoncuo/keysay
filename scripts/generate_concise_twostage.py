#!/usr/bin/env python3
"""Two-stage generation for the rambling -> concise-message corpus.

Neither teacher should do both halves. Measured on ~1,400 pairs each:

  gemini-3-flash  writes genuinely messy dictation (40% of inputs contain a
                  doubled word, 1.1 fillers each) but when it rewrites, it buys
                  terseness by dropping stated reasons.
  gpt-5.6-sol     rewrites faithfully, keeping the reasons gemini discards, but
                  its "rambling" inputs barely ramble (13% doubling, 0.4 fillers)
                  — so its apparent care was partly an easier exam.

So each writes only the half it is good at. Stage 1 asks gemini for INPUTS
alone; stage 2 asks Sol to rewrite them. This is the same move that fixed the
passthrough and already_tight categories: stop asking one model for a pair, and
construct the pair from two controlled halves.

Usage:
    python3 scripts/generate_concise_twostage.py --count 800 --output twostage.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from audit_corrections import kept_retraction  # noqa: E402
from concise_invariants import check, compression, relay_preserved  # noqa: E402
from generate_concise_data import (  # noqa: E402
    CATEGORIES, RULES, STYLE, TOPICS, fewshot_block,
)

INPUT_MODEL = "google/gemini-3-flash-preview"
REWRITE_MODEL = "openai/gpt-5.6-sol"

UTTERANCES_SCHEMA = {
    "type": "object",
    "properties": {"utterances": {"type": "array", "items": {"type": "string"}}},
    "required": ["utterances"],
    "additionalProperties": False,
}

# Indexed so a rewrite can never be silently paired with the wrong input.
REWRITES_SCHEMA = {
    "type": "object",
    "properties": {
        "rewrites": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "message": {"type": "string"}},
                "required": ["i", "message"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["rewrites"],
    "additionalProperties": False,
}


def call(messages, api_key, schema, model, max_tokens=16000, temperature=1.0):
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens,
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "d", "strict": True, "schema": schema}}}
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}", "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=240)
    d = json.loads(r.stdout)
    if "choices" not in d:
        raise RuntimeError(str(d)[:200])
    return json.loads(d["choices"][0]["message"]["content"])


def stage1_inputs(category, description, count, api_key, language):
    """gemini writes the raw dictation only — no rewrite, no pair."""
    mix = {"mixed": "Half Spanish (Spain, colloquial), half English.",
           "es": "EVERY utterance in Spanish (Spain, colloquial).",
           "en": "EVERY utterance in English."}[language]
    style = STYLE.replace("LANGUAGE_MIX", mix)
    prompt = (
        f"Write {count} raw speech-to-text transcripts of somebody rambling into a "
        f"dictation button.\n\nSITUATION: {description}\n\n{style}\n\n"
        "Return ONLY the raw transcripts. Do NOT clean them up, do NOT write the "
        "tidy version, do NOT produce pairs.\n"
        "They must be genuinely messy: repeated words ('the the the', 'que que'), "
        "stacked fillers, false starts, thinking aloud, missing punctuation. "
        "At least half must contain a repeated word.\n"
        f"Vary topic widely: {TOPICS}")
    out = call([{"role": "system", "content": "You write realistic raw dictation as JSON."},
                {"role": "user", "content": prompt}], api_key, UTTERANCES_SCHEMA, INPUT_MODEL)
    return [u.strip() for u in out["utterances"] if u.strip()]


def stage2_rewrite(inputs, category, api_key, batch=12):
    """Sol turns each transcript into the message the speaker meant to send."""
    results = {}
    for start in range(0, len(inputs), batch):
        chunk = inputs[start:start + batch]
        listing = "\n".join(f"{i}. {t}" for i, t in enumerate(chunk))
        prompt = (
            "Rewrite each raw dictation transcript below into the short, direct "
            "message the speaker meant to send.\n\n"
            f"{RULES}\n{fewshot_block(category)}\n"
            "Return one rewrite per input, keyed by its index.\n\n"
            f"TRANSCRIPTS:\n{listing}")
        try:
            out = call([{"role": "system",
                         "content": "You rewrite dictation into concise messages. "
                                    "You never add information the speaker did not give."},
                        {"role": "user", "content": prompt}],
                       api_key, REWRITES_SCHEMA, REWRITE_MODEL, temperature=0.3)
        except Exception as exc:
            print(f"      rewrite batch failed ({str(exc)[:60]})")
            continue
        for r in out["rewrites"]:
            i = r["i"]
            if 0 <= i < len(chunk) and r["message"].strip():
                results[start + i] = r["message"].strip()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=800)
    ap.add_argument("--output", default="twostage.json")
    ap.add_argument("--language", default="mixed", choices=["mixed", "es", "en"])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--only", default=None,
                    help="Generate one category only, e.g. ramble_with_correction. "
                         "Lets a thin category be topped up without regenerating the "
                         "whole corpus.")
    ap.add_argument("--max-ratio", type=float, default=0.95)
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    args = ap.parse_args()
    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    total_w = (next(w for n, w, _ in CATEGORIES if n == args.only)
               if args.only else sum(w for _, w, _ in CATEGORIES))
    unit = max(1, args.count // (total_w * args.rounds))
    kept, rej = [], {"invented": 0, "dropped_name": 0, "readdressed": 0,
                     "kept_retraction": 0, "contract": 0, "unrewritten": 0}

    for rnd in range(args.rounds):
        for name, weight, desc in CATEGORIES:
            if args.only and name != args.only:
                continue
            n = unit * weight
            if name == "already_tight":
                # No rewriting involved: the message is already the message.
                try:
                    msgs = stage1_inputs(name, desc, n, args.api_key, args.language)
                except Exception as exc:
                    print(f"  {name}: stage1 failed ({str(exc)[:60]})")
                    continue
                kept += [{"input": m, "output": m, "category": name} for m in msgs]
                print(f"  r{rnd+1} {name:24} {len(msgs):>3} kept")
                continue

            try:
                raws = stage1_inputs(name, desc, n, args.api_key, args.language)
            except Exception as exc:
                print(f"  {name}: stage1 failed ({str(exc)[:60]})")
                continue
            rewrites = stage2_rewrite(raws, name, args.api_key)
            ok = 0
            for i, raw in enumerate(raws):
                out = rewrites.get(i)
                if not out:
                    rej["unrewritten"] += 1
                    continue
                v = check(raw, out)
                if not v["ok"]:
                    rej["invented"] += 1
                    continue
                if v["dropped_names"]:
                    rej["dropped_name"] += 1
                    continue
                if kept_retraction(raw, out):
                    # Carried the value the speaker retracted. Both values appear
                    # in the input, so the entity check passes it.
                    rej["kept_retraction"] = rej.get("kept_retraction", 0) + 1
                    continue
                if not relay_preserved(raw, out):
                    rej["readdressed"] += 1
                    continue
                ratio = compression(raw, out)
                if ratio > args.max_ratio or ratio < 0.2:
                    rej["contract"] += 1
                    continue
                kept.append({"input": raw, "output": out, "category": name})
                ok += 1
            print(f"  r{rnd+1} {name:24} {ok:>3} kept / {len(raws)-ok:>3} rejected")
            time.sleep(1)

    seen, final = set(), []
    for e in kept:
        k = e["input"].strip().lower()
        if k not in seen:
            seen.add(k)
            final.append(e)

    bad = [e for e in final
           if not check(e["input"], e["output"])["ok"] or not relay_preserved(e["input"], e["output"])]
    assert not bad, bad[:2]
    with open(args.output, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    ramble = [e for e in final if e["category"] != "already_tight"]
    print(f"\nSaved {len(final)} pairs to {args.output}")
    print(f"  rejected: {rej}")
    if ramble:
        print(f"  compression (rambles): "
              f"{sum(compression(e['input'], e['output']) for e in ramble)/len(ramble):.0%}")


if __name__ == "__main__":
    main()
