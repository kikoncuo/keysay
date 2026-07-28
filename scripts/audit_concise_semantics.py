#!/usr/bin/env python3
"""Audit rambling->concise pairs for meaning errors the entity check cannot see.

`concise_invariants` catches invented or dropped names, numbers and dates. It is
blind to drift that preserves every entity:

    "no puedo ir el martes"  -> "Puedo ir el martes."      negation flipped
    "¿puedes revisarlo?"     -> "Revísalo."                request became an order
    "creo que no ha salido"  -> "El pedido no ha salido."  hedge dropped, now asserted
    "the tests are failing"  -> "I pushed the fix, but..." content invented

These are the errors that actually reach the user, because a message can be
entirely wrong while every proper noun in it is correct.

Two passes. Cheap deterministic checks catch negation, speech act and hedging.
An LLM judge catches invented content, which has no structural signature.

Usage:
    python3 scripts/audit_concise_semantics.py --input concise_merged.json --sample 200
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))

MODEL = "google/gemini-3-flash-preview"

_NEG = re.compile(
    r"\b(no|not|n't|nunca|never|nada|nothing|ningún|ninguna|ni|tampoco|sin|without|"
    r"can't|cannot|won't|don't|doesn't|didn't|puedo|podré)\b", re.IGNORECASE)
# "no puedo" style negation only — bare "no" as a discourse marker is excluded
# by requiring it to precede a verb-ish token, approximated by any word.
_NEG_CORE = re.compile(
    r"\b(no|not|n't|nunca|never|nada|ningún|ninguna|tampoco|sin|without|can't|"
    r"cannot|won't|don't|doesn't|didn't)\b", re.IGNORECASE)

_HEDGE = re.compile(
    r"\b(creo que|me parece|quizás|quizas|puede que|a lo mejor|igual|"
    r"i think|maybe|perhaps|probably|might|not sure|posiblemente)\b", re.IGNORECASE)

_QUESTION = re.compile(r"[?¿]")

_REQUEST = re.compile(
    r"\b(podrías|podrias|puedes|puede|podría|podria|can you|could you|would you|"
    r"please|por favor|te importa|si puedes)\b", re.IGNORECASE)


def heuristic_flags(raw: str, out: str) -> list[str]:
    flags = []
    n_in, n_out = len(_NEG_CORE.findall(raw)), len(_NEG_CORE.findall(out))
    if n_in > 0 and n_out == 0:
        flags.append("negation_lost")
    elif n_in == 0 and n_out > 0:
        flags.append("negation_added")

    if _QUESTION.search(raw) and not _QUESTION.search(out) and not _REQUEST.search(out):
        flags.append("question_became_statement")

    if _HEDGE.search(raw) and not _HEDGE.search(out):
        flags.append("hedge_dropped")

    if _REQUEST.search(raw) and not (_REQUEST.search(out) or _QUESTION.search(out)):
        flags.append("request_became_order")
    return flags


RUBRIC = """You audit a rewrite of rambling dictation into a concise message.

The rewrite MAY reorder, shorten, add politeness, fix grammar, and normalise
numbers and acronyms. It MUST NOT change what the speaker actually said.

Report a problem ONLY for a real change in meaning:
- states something the speaker never said (an action taken, a reason, a status)
- flips or drops a negation
- turns a hesitant statement into a confident one, or vice versa
- changes who does what, or to whom
- turns a question into an assertion, or an offer into a commitment

Do NOT report: shortening, dropped filler, added greetings or "please",
reordering, or normalised numbers and acronyms.

verdict "ok" if meaning is preserved, "changed" if not. If "changed", quote the
specific added or altered claim in `detail`."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["ok", "changed"]},
        "detail": {"type": "string"},
    },
    "required": ["verdict", "detail"],
    "additionalProperties": False,
}


def judge(raw, out, api_key):
    payload = {
        "model": MODEL, "temperature": 0.0, "max_tokens": 800,
        "messages": [{"role": "system", "content": RUBRIC},
                     {"role": "user", "content": f"SPOKEN:\n{raw}\n\nREWRITE:\n{out}"}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "a", "strict": True, "schema": SCHEMA}},
    }
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}", "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=90)
    d = json.loads(r.stdout)
    if "choices" not in d:
        raise RuntimeError(str(d)[:150])
    return json.loads(d["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="concise_merged.json")
    ap.add_argument("--sample", type=int, default=200, help="Pairs to send to the judge")
    ap.add_argument("--output", help="Write the cleaned corpus here (drops 'changed' pairs)")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    data = json.load(open(args.input))
    rambles = [e for e in data if e.get("category") != "already_tight"]

    # Pass 1 — deterministic, whole corpus.
    counts, flagged = {}, []
    for e in rambles:
        f = heuristic_flags(e["input"], e["output"])
        for k in f:
            counts[k] = counts.get(k, 0) + 1
        if f:
            flagged.append((e, f))
    print(f"corpus {len(data)} pairs ({len(rambles)} rewrites, "
          f"{len(data)-len(rambles)} already-tight)\n")
    print("PASS 1 — deterministic checks")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:28} {v:>4}  ({v/len(rambles):.1%})")
    for e, f in flagged[:5]:
        print(f"\n  [{','.join(f)}]")
        print(f"    IN : {e['input'][:110]}")
        print(f"    OUT: {e['output'][:110]}")

    # Pass 2 — judge a random sample for invented content.
    rng = random.Random(args.seed)
    sample = rng.sample(rambles, min(args.sample, len(rambles)))
    changed, errors = [], 0
    print(f"\nPASS 2 — judging {len(sample)} sampled rewrites for meaning change")
    for i, e in enumerate(sample):
        try:
            v = judge(e["input"], e["output"], args.api_key)
        except Exception:
            errors += 1
            continue
        if v["verdict"] == "changed":
            changed.append((e, v["detail"]))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(sample)}  changed={len(changed)}")

    rate = len(changed) / max(1, len(sample) - errors)
    print(f"\n  meaning changed: {len(changed)}/{len(sample)-errors}  ({rate:.1%})")
    for e, why in changed[:8]:
        print(f"\n  {why[:150]}")
        print(f"    IN : {e['input'][:110]}")
        print(f"    OUT: {e['output'][:110]}")

    if args.output:
        bad_inputs = {e["input"] for e, _ in changed} | {e["input"] for e, _ in flagged}
        clean = [e for e in data if e["input"] not in bad_inputs]
        json.dump(clean, open(args.output, "w"), indent=2, ensure_ascii=False)
        print(f"\nWrote {len(clean)} pairs to {args.output} "
              f"(dropped {len(data)-len(clean)})")


if __name__ == "__main__":
    main()
