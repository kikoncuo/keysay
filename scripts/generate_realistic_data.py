#!/usr/bin/env python3
"""Generate synthetic corrector training data matched to real ASR output.

The previous generator produced text that reads like written Spanish: 98%
capitalised, 99% ending in a full stop, never longer than 37 words, and with
every self-correction announced by an explicit "no"/"perdón". Real Qwen3-ASR
output does not look like that, and a model trained on it scored 96% delete-F1
on synthetic data but 57% on real speech.

The distribution below is measured from labelled real dictations
(dataset_real/test.jsonl). The failure cases in FAILURE_MODES are the ones the
shipped model actually got wrong on real input, so each category exists to
cover an observed gap rather than an imagined one.

Usage:
    export OPENROUTER_KEY=...
    python3 scripts/generate_realistic_data.py --count 400 --output realistic_v1.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from label_invariants import added_words, is_deletion_only  # noqa: E402

MODEL = "google/gemini-3-flash-preview"

# Measured from dataset_real/test.jsonl.
STYLE = """STYLE — match real speech-to-text output, not written prose:
- Exactly one third of inputs start with a lowercase letter. The other TWO THIRDS
  start with a normal capital letter. Do not make everything lowercase.
- Only about 8% lack final punctuation. The large majority DO end in a full stop
  or question mark — ASR punctuates most of the time.
- Length distribution: median 8 words, 75th pct 15, 90th pct 34, max ~100.
  Most are SHORT. Roughly 10% must exceed 40 words and ramble across several
  clauses without paragraph breaks.
- LANGUAGE_MIX. Never translate; keep one language per example.
- Spanish fillers as actually spoken: vale, venga, bueno, oye, a ver, pues,
  o sea, en plan. English: um, uh, like, so, basically, I mean, you know.
- Include ASR-style artifacts: missing commas, run-on clauses, an occasional
  mistranscribed proper noun left AS IS (never "fix" it — that is not deletion).
"""

RULES = """RULES for the cleaned output:
- DELETIONS ONLY. Every word in the output must already appear in the input, in
  the same order. You may never add, replace, reorder or re-spell a word.
- Re-capitalising the first word after a deletion is allowed. Dropping a comma
  left orphaned by a deletion is allowed. Nothing else.
- On a self-correction, keep the FINAL version and delete the retracted one
  plus its cue. "Create an agents.md, no sorry, a cloud.md" -> "Create a cloud.md"
  (NOT "Create an agents.md" — never keep the retracted version).
- If deleting leaves a terse phrase, that is correct. Do not reach backwards for
  earlier words to make it read more fully.
- Never delete meaningful content. "Bueno no pero casi porque..." -> drop only
  "Bueno"; "no pero casi" is real content.
"""

# (name, weight, description). Weights set the mix: the two passthrough
# categories together carry half the corpus, matching how much real dictation
# needs no edit at all.
FAILURE_MODES = [
    ("leading_filler", 1,
     "A single filler at the very start (vale, venga, bueno, oye, a ver, pues, so, um), "
     "rest of the sentence completely fluent. Output = input minus that first word. "
     "Make many of these lowercase-initial and short (5-12 words)."),
    ("word_doubling", 1,
     "An accidental repeated word mid-sentence, the kind ASR transcribes verbatim: "
     "'no sé si si me cuadra', 'mention that that training', \"Madrid's Madrid's primary\". "
     "Output deletes exactly one copy. No other change."),
    ("cueless_false_start", 1,
     "A false start with NO correction cue. The abandoned part must be an "
     "INCOMPLETE fragment or an immediate restatement of the same idea — never a "
     "second complete clause carrying its own information.\n"
     "GOOD: 'acabo de tomar pulsar el botón' -> delete 'tomar' (abandoned verb).\n"
     "GOOD: 'te lo mando te lo envío esta tarde' -> delete 'te lo mando' (restated).\n"
     "BAD (never generate): 'the weather is nice let's go for a walk' — two valid "
     "clauses, nothing to delete.\n"
     "BAD (never generate): 'mañana tengo dentista voy el viernes' — both clauses "
     "informative.\n"
     "The deleted span must be UNGRAMMATICAL or REDUNDANT on its own."),
    ("retraction_numeric", 1,
     "The speaker states a value then corrects it, sometimes twice, with cues "
     "(no, perdón, espera, mejor, actually, make it). Output keeps ONLY the final value. "
     "Vary where the retraction lands; some should cross a sentence boundary."),
    ("long_rambling", 1,
     "MINIMUM 45 words, target 60-100. Several clauses, 1-3 disfluencies scattered "
     "through it, run-on style with few full stops — someone thinking aloud into a "
     "dictation button. Do NOT write short examples for this category; anything "
     "under 45 words is wrong."),
    ("passthrough_clean", 3,
     "Completely fluent. Output IDENTICAL to input. Half should be lowercase-initial "
     "or lack final punctuation so 'messy-looking' is not a cue to edit."),
    ("passthrough_trap", 2,
     "Completely fluent BUT contains a cue word used in its LITERAL grammatical role "
     "— as a verb, adjective or noun, never as a discourse marker:\n"
     "  'La entrada vale veinte euros' (vale = costs)\n"
     "  'Es un restaurante muy bueno' (bueno = adjective)\n"
     "  'Oye los consejos de tu madre' (oye = imperative *listen to*)\n"
     "  'No puedo ir mañana' (no = negation)\n"
     "  'I like the second design' (like = verb)\n"
     "CRITICAL: the cue word must NOT be a removable discourse marker. If deleting "
     "the leading word would still leave a complete grammatical sentence with the "
     "same meaning, it is a FILLER and does NOT belong in this category. "
     "Never generate 'oye acuérdate de...' or 'bueno pues entonces...' here — those "
     "are fillers, not traps. Output MUST equal input exactly."),
]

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

# Passthrough examples are requested as bare utterances, never as pairs. Asked
# for a pair the teacher reliably ignores the category, invents a disfluency and
# cleans it — it pattern-matches "cleaner training data" to the default shape.
# Generating only the input and setting output := input in code makes the
# no-edit contract structurally impossible to violate.
UTTERANCE_SCHEMA = {
    "type": "object",
    "properties": {"utterances": {"type": "array", "items": {"type": "string"}}},
    "required": ["utterances"],
    "additionalProperties": False,
}


def call(messages, api_key, schema, max_tokens=16000, temperature=1.0):
    payload = {
        "model": MODEL, "messages": messages,
        "temperature": temperature, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "d", "strict": True, "schema": schema}},
    }
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}",
         "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=180,
    )
    data = json.loads(r.stdout)
    if "choices" not in data:
        raise RuntimeError(data.get("error", data))
    return json.loads(data["choices"][0]["message"]["content"])


TOPICS = ("chat with a partner, work requests, medical appointments, dictating "
          "code instructions, errands, scheduling, travel. Do not reuse sentence "
          "templates or opening words.")


def generate(category, description, count, api_key, language="mixed"):
    """Return [{input, output}] for one category."""
    mix = {
        "mixed": "Half Spanish (Spain, colloquial), half English.",
        "es": "EVERY example in Spanish (Spain, colloquial). No English at all.",
        "en": "EVERY example in English. No Spanish at all.",
    }[language]
    style = STYLE.replace("LANGUAGE_MIX", mix)
    if category.startswith("passthrough"):
        prompt = (
            f"Write {count} utterances someone dictated by voice. {description}\n\n"
            f"{style}\n"
            "CRITICAL: every utterance must be completely FLUENT — no fillers, no "
            "repetitions, no self-corrections, nothing a cleaner would remove. Do NOT "
            "produce before/after pairs; return the utterances only.\n"
            f"About one third must start with a lowercase letter; the rest normally.\n"
            f"Vary topic widely: {TOPICS}"
        )
        utts = call([{"role": "system", "content": "You write realistic dictated speech as JSON."},
                     {"role": "user", "content": prompt}], api_key, UTTERANCE_SCHEMA)["utterances"]
        # output := input, so the no-edit contract cannot be broken.
        return [{"input": u, "output": u} for u in utts if u.strip()]

    prompt = (
        f"Generate {count} training examples for a speech-transcription cleaner.\n\n"
        f"CATEGORY: {description}\n\n{style}\n{RULES}\n"
        "The output must differ from the input by deletions only — if nothing needs "
        "removing, the example does not belong in this category.\n"
        "About one third of inputs start with a lowercase letter; the rest normally. "
        "Preserve the input's capitalisation in the output except where a deletion "
        "removed the first word.\n"
        f"Vary topic widely: {TOPICS}"
    )
    return call([{"role": "system", "content": "You produce NLP training data as JSON."},
                 {"role": "user", "content": prompt}], api_key, SCHEMA)["examples"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--output", default="realistic_v1.json")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    ap.add_argument("--language", default="mixed", choices=["mixed","es","en"])
    ap.add_argument("--rounds", type=int, default=1,
                    help="Repeat the category sweep N times for more volume")
    args = ap.parse_args()

    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not args.api_key:
        print("Set OPENROUTER_KEY or pass --api-key")
        sys.exit(1)

    total_weight = sum(w for _, w, _ in FAILURE_MODES)
    unit = max(1, args.count // (total_weight * args.rounds))
    kept, dropped = [], []

    for rnd in range(args.rounds):
        for name, weight, desc in FAILURE_MODES:
            try:
                batch = generate(name, desc, unit * weight, args.api_key, args.language)
            except Exception as exc:
                print(f"  {name}: generation failed ({str(exc)[:80]})")
                continue
            ok = [e for e in batch if is_deletion_only(e["input"], e["output"])]
            bad = [e for e in batch if not is_deletion_only(e["input"], e["output"])]
            # Enforce the category contract: passthrough must not edit.
            if name.startswith("passthrough"):
                edited = [e for e in ok if e["input"].strip() != e["output"].strip()]
                ok = [e for e in ok if e["input"].strip() == e["output"].strip()]
                bad += edited
            else:
                noop = [e for e in ok if e["input"].strip() == e["output"].strip()]
                ok = [e for e in ok if e["input"].strip() != e["output"].strip()]
                bad += noop
            kept += [{**e, "category": name} for e in ok]
            dropped += bad
            print(f"  r{rnd+1} {name:22} {len(ok):>3} kept / {len(bad):>3} rejected")
            time.sleep(1)

    seen, final = set(), []
    for e in kept:
        k = e["input"].strip().lower()
        if k and k not in seen:
            seen.add(k)
            final.append({"input": e["input"], "output": e["output"], "category": e["category"]})

    bad = [e for e in final if not is_deletion_only(e["input"], e["output"])]
    if bad:
        print(f"ERROR: {len(bad)} survived that violate the invariant")
        sys.exit(1)

    with open(args.output, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    pt = sum(1 for e in final if e["input"].strip() == e["output"].strip())
    low = sum(1 for e in final if e["input"][:1].islower())
    print(f"\nSaved {len(final)} unique examples to {args.output}")
    print(f"  rejected by invariant/contract : {len(dropped)}")
    print(f"  passthrough                    : {pt} ({pt/len(final):.0%})   target ~50%")
    print(f"  lowercase-initial              : {low} ({low/len(final):.0%})   target ~33%")


if __name__ == "__main__":
    main()
