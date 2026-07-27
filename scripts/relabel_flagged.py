#!/usr/bin/env python3
"""Re-judge training pairs whose labels are internally contradictory.

Two defects were measured in dataset_v5:

1. Spanish discourse markers are labelled inconsistently — `oye` is deleted in
   46 examples and kept in 54, `bueno` 49/30, `venga` 44/25. Some "kept" cases
   are legitimate (`oye a los niños gritar` is the verb *to hear*), but many are
   plain fillers mislabelled as passthrough. English fillers are clean by
   comparison (`um` 27/1), which is very likely why Spanish precision trails
   English by 18 points.

2. 9.4% of edits delete a complete, independent clause rather than a
   disfluency (`the weather is quite nice let's go for a walk` ->
   `let's go for a walk`). The cueless_false_start prompt was too loose.

Rather than guess, each flagged pair is re-judged against an explicit rubric
and relabelled. Pairs the judge marks unusable are dropped.

Usage:
    python3 scripts/relabel_flagged.py --input dataset_v5 --output relabelled.json
"""

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from label_invariants import is_deletion_only, tokens  # noqa: E402

MODEL = "google/gemini-3-flash-preview"

RUBRIC = """You are auditing training labels for a speech-transcription cleaner.
The cleaner may ONLY delete words — never add, replace or reorder.

Decide, for the given utterance, which words (if any) should be deleted.

A leading word like vale / venga / bueno / pues / oye / o sea / a ver / um / uh
is a FILLER and must be DELETED when removing it leaves a complete, grammatical
sentence with unchanged meaning:
  "oye acuérdate de sacar la basura"  -> delete "oye"
  "bueno pues entonces quedamos así"  -> delete "bueno pues"
  "vale te llamo luego"               -> delete "vale"

The same word is CONTENT and must be KEPT when it functions as a verb,
adjective or noun:
  "Oye los consejos de tu madre"   -> "oye" is the imperative *listen to*. KEEP.
  "oye a los niños gritar"         -> "oye" is the verb *hears*. KEEP.
  "La entrada vale veinte euros"   -> "vale" is *costs*. KEEP.
  "Es un restaurante muy bueno"    -> "bueno" is an adjective. KEEP.
  "No vale la pena"                -> KEEP.

NEVER delete a complete independent clause that carries its own information.
A false start is an ABANDONED or IMMEDIATELY RESTATED fragment, not a second
sentence:
  "acabo de tomar pulsar el botón"      -> delete "tomar" (abandoned verb)
  "te lo mando te lo envío esta tarde"  -> delete "te lo mando" (restated)
  "the weather is nice let's go for a walk" -> DELETE NOTHING. Two valid clauses.
  "mañana tengo dentista voy el viernes"    -> DELETE NOTHING. Both informative.

For a self-correction, keep the FINAL version and delete the retracted one plus
its cue. Never keep the retracted version.

Return the cleaned text. If nothing should be deleted, return the input
unchanged. Output must be the input minus deleted words, nothing else."""

SCHEMA = {
    "type": "object",
    "properties": {
        "cleaned": {"type": "string"},
        "verdict": {"type": "string", "enum": ["edit", "passthrough", "unusable"]},
    },
    "required": ["cleaned", "verdict"],
    "additionalProperties": False,
}

LEAD_FILLERS = set("um uh eh ehm vale venga bueno oye pues osea".split())


def read_split(d):
    rows = []
    for name in ("train", "valid"):
        p = os.path.join(d, f"{name}.jsonl")
        for line in open(p):
            if line.strip():
                m = json.loads(line)["messages"]
                rows.append((
                    next(x["content"] for x in m if x["role"] == "user"),
                    next(x["content"] for x in m if x["role"] == "assistant"),
                ))
    return rows


def removed_words(raw, clean):
    rt, ct = tokens(raw), tokens(clean)
    it = iter(ct)
    cur = next(it, None)
    out = []
    for w in rt:
        if w == cur:
            cur = next(it, None)
        else:
            out.append(w)
    return out


def flag(rows):
    """Return (flagged, ok) — pairs whose label is suspect vs the rest."""
    flagged, ok = [], []
    for raw, clean in rows:
        rt = tokens(raw)
        is_pt = rt == tokens(clean)
        rem = [] if is_pt else removed_words(raw, clean)
        suspect = False
        # passthrough that starts with an unambiguous filler
        if is_pt and rt and rt[0] in LEAD_FILLERS:
            suspect = True
        # edit that removed no filler and no doubled word -> likely content
        if not is_pt:
            doubled = any(re.search(rf"\b{re.escape(w)}\s+{re.escape(w)}\b", raw, re.I) for w in rem)
            cue = set(rem) & (LEAD_FILLERS | set(
                "no perdón perdon espera mejor wait sorry actually instead like so basically "
                "well anyway right mira claro digo sea ver plan maybe make".split()))
            if not doubled and not cue:
                suspect = True
            # removing more than half a long utterance
            if len(tokens(clean)) < 0.5 * len(rt) and len(rt) > 8:
                suspect = True
        (flagged if suspect else ok).append((raw, clean))
    return flagged, ok


def judge(raw, api_key):
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": RUBRIC},
                     {"role": "user", "content": raw}],
        "temperature": 0.0, "max_tokens": 2000,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "j", "strict": True, "schema": SCHEMA}},
    }
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}",
         "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=90,
    )
    d = json.loads(r.stdout)
    if "choices" not in d:
        raise RuntimeError(str(d)[:200])
    return json.loads(d["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dataset_v5")
    ap.add_argument("--output", default="relabelled.json")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    args = ap.parse_args()
    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    rows = read_split(args.input)
    flagged, ok = flag(rows)
    print(f"{len(rows)} pairs: {len(flagged)} flagged for re-judging, {len(ok)} kept as-is")

    fixed, dropped, changed = [], 0, 0
    for i, (raw, old) in enumerate(flagged):
        try:
            v = judge(raw, args.api_key)
        except Exception:
            dropped += 1
            continue
        new = v["cleaned"].strip()
        if v["verdict"] == "unusable" or not is_deletion_only(raw, new):
            dropped += 1
            continue
        if tokens(new) != tokens(old):
            changed += 1
        fixed.append({"input": raw, "output": new})
        if (i + 1) % 50 == 0:
            print(f"  judged {i+1}/{len(flagged)}  changed={changed} dropped={dropped}")

    out = [{"input": r, "output": c} for r, c in ok] + fixed
    bad = [p for p in out if not is_deletion_only(p["input"], p["output"])]
    assert not bad, bad[:2]
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nrelabelled {changed} of {len(flagged)} flagged, dropped {dropped}")
    print(f"wrote {len(out)} pairs to {args.output}")


if __name__ == "__main__":
    main()
