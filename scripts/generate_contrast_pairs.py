#!/usr/bin/env python3
"""Generate volume for the ambiguous-cue contrast set, seeded by hand-written pairs.

The trained model fails on "no espera" while handling "no perdón" and "no wait"
correctly. The cause is that `espera` is both a retraction cue and the verb
"wait", and the corpus carries too few examples of either sense to separate them.

Hand-written pairs in correction_contrasts.py fix the shape but not the volume:
`espera` has 8 cue and 8 word examples, where the corrector needed roughly 130
and 54 before the equivalent `oye` ambiguity resolved.

So the hand-written pairs become few-shot seeds and the generator supplies the
volume. Each request asks for ONE word in ONE role, because asking for both at
once produced batches skewed to whichever reading the model finds more natural.

Usage:
    python3 scripts/generate_contrast_pairs.py --per-role 45 --output contrasts.json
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
from correction_contrasts import all_pairs  # noqa: E402

MODEL = "google/gemini-3-flash-preview"

WORDS = {
    "espera": ("Spanish", "espera / esperar",
               "a retraction cue: 'a las seis no espera a las siete'",
               "the ordinary verb 'to wait' or the noun 'wait': "
               "'espera un momento', 'la lista de espera', 'espera a que confirmen'"),
    "wait":   ("English", "wait",
               "a retraction cue: 'tuesday wait no wednesday'",
               "the ordinary verb or noun: 'wait for the health check', 'the wait was an hour'"),
    "mejor":  ("Spanish", "mejor",
               "a retraction cue: 'el jueves no mejor el viernes'",
               "the comparative adjective or adverb: 'este método es mejor', 'cuanto antes mejor'"),
    "digo":   ("Spanish", "digo",
               "a retraction cue: 'a las siete digo a las ocho'",
               "the ordinary verb 'I say': 'siempre digo lo mismo', 'cuando digo mañana'"),
    "actually": ("English", "actually",
               "a retraction cue: 'at three actually make it four'",
               "a genuine contrastive adverb: 'the numbers were actually better'"),
    "perdon": ("Spanish", "perdón / perdona",
               "a retraction cue: 'cinco no perdón ocho'",
               "a genuine apology: 'perdona que te escriba tan tarde', 'le pedí perdón'"),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"input": {"type": "string"}, "output": {"type": "string"}},
                "required": ["input", "output"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["examples"],
    "additionalProperties": False,
}


def call(messages, api_key, max_tokens=16000):
    payload = {"model": MODEL, "messages": messages, "temperature": 1.0,
               "max_tokens": max_tokens,
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "d", "strict": True, "schema": SCHEMA}}}
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}", "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=180)
    d = json.loads(r.stdout)
    if "choices" not in d:
        raise RuntimeError(str(d)[:200])
    return json.loads(d["choices"][0]["message"]["content"])["examples"]


def seeds_for(word, role):
    """Hand-written pairs for this word and role, as worked examples."""
    tag = f"{word}_{role}"
    return [(r, c) for r, c, t in all_pairs() if t == tag]


def build_prompt(word, role, count):
    lang, label, cue_desc, word_desc = WORDS[word]
    shots = seeds_for(word, role)[:4]
    worked = "\n".join(f"\nSPOKEN:  {r}\nMESSAGE: {c}" for r, c in shots)

    if role == "cue":
        job = (
            f"In every example, '{label}' must be {cue_desc}.\n"
            "The speaker states a value, then corrects it. The MESSAGE keeps ONLY the "
            "corrected value. The retracted value must NOT appear anywhere in the output, "
            "and the cue word itself must be gone.")
    else:
        job = (
            f"In every example, '{label}' must be {word_desc}.\n"
            "There is NO correction here — nothing is being retracted. The word is "
            "ordinary vocabulary and must SURVIVE into the message. Do not delete it and "
            "do not treat the sentence as if a value were being corrected.")

    return (
        f"Generate {count} training pairs for a dictation-to-message rewriter.\n"
        f"Language: {lang}. Every example in {lang}, none in any other language.\n\n"
        f"{job}\n\n"
        "The SPOKEN side is raw speech-to-text: lowercase, little punctuation, repeated "
        "words, fillers, thinking aloud. 15-45 words.\n"
        "The MESSAGE side is the short direct message the speaker meant to send.\n"
        "Never invent a person, place, date or quantity the speaker did not give. "
        "Never change who the message is addressed to.\n"
        f"\nWORKED EXAMPLES — follow these exactly:\n{worked}\n\n"
        "Vary topic widely: partner, work, medical, errands, scheduling, travel, school. "
        "Use varied invented names. Do not reuse sentence templates.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-role", type=int, default=45)
    ap.add_argument("--output", default="contrasts.json")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    args = ap.parse_args()
    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    kept, rej = [], {"invented": 0, "dropped": 0, "kept_retraction": 0,
                     "role_violation": 0, "relay": 0}

    for word in WORDS:
        for role in ("cue", "word"):
            try:
                batch = call([{"role": "system", "content": "You produce NLP training data as JSON."},
                              {"role": "user", "content": build_prompt(word, role, args.per_role)}],
                             args.api_key)
            except Exception as exc:
                print(f"  {word}_{role}: failed ({str(exc)[:60]})")
                continue
            ok = 0
            for e in batch:
                raw, out = e["input"].strip(), e["output"].strip()
                if not raw or not out:
                    continue
                v = check(raw, out)
                if not v["ok"]:
                    rej["invented"] += 1
                    continue
                if v["dropped_names"]:
                    rej["dropped"] += 1
                    continue
                if not relay_preserved(raw, out):
                    rej["relay"] += 1
                    continue
                if kept_retraction(raw, out):
                    rej["kept_retraction"] += 1
                    continue
                # Enforce the role: a "word" example must keep the word, a "cue"
                # example must drop it. Without this the generator drifts toward
                # whichever reading it finds more natural.
                stem = word[:5].lower()
                in_out = stem in out.lower()
                if role == "word" and not in_out:
                    rej["role_violation"] += 1
                    continue
                if role == "cue" and in_out:
                    rej["role_violation"] += 1
                    continue
                kept.append({"input": raw, "output": out,
                             "category": "ramble_with_correction",
                             "source": "twostage", "contrast": f"{word}_{role}"})
                ok += 1
            print(f"  {word}_{role:5} {ok:>3} kept / {len(batch)-ok:>3} rejected")
            time.sleep(1)

    # Hand-written seeds go in verbatim — they are the ground truth for shape.
    for raw, concise, tag in all_pairs():
        kept.append({"input": raw, "output": concise,
                     "category": "ramble_with_correction",
                     "source": "handwritten", "contrast": tag})

    seen, final = set(), []
    for e in kept:
        k = e["input"].strip().lower()
        if k not in seen:
            seen.add(k)
            final.append(e)

    with open(args.output, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    from collections import Counter
    c = Counter(e["contrast"] for e in final)
    print(f"\nSaved {len(final)} pairs to {args.output}")
    print(f"  rejected: {rej}")
    print("  role balance:")
    for w in WORDS:
        print(f"    {w:9} cue={c.get(w+'_cue', 0):>3}  word={c.get(w+'_word', 0):>3}")


if __name__ == "__main__":
    main()
