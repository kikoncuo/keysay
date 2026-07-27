#!/usr/bin/env python3
"""Generate text correction training data via Gemini distillation.

Usage:
    export OPENROUTER_KEY="sk-or-v1-..."
    python3 scripts/generate_training_data.py --count 200 --output training_data_v3.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

from label_invariants import added_words, is_deletion_only

SYSTEM_PROMPT = """You clean speech-to-text transcriptions into ready-to-send chat messages.

You may ONLY delete words. You may never add, replace, or reorder them. The
cleaned message must be the input with some spans removed — nothing else.

Two operations:

1. Self-corrections: when the speaker says X then corrects to Y (signals: "no", "no no", "perdón", "wait", "actually"), delete X and the correction signal, keeping Y. Keep everything before and after the correction unchanged.
   - This can cross sentence boundaries: "X. No, Y" or "X. No no, Y" means Y replaces X.
   - If deleting X leaves an elliptical phrase ("Use the GET method, no, use POST." -> "Use POST."), that is correct. Do NOT reach back for earlier words to make it read more fully.

2. Fillers: delete um, uh, eh, vale (at start only), pues, mira, you know, like, basically

"bueno" or "o sea" before a rephrasing = correction signal.

Re-capitalising the first word after a deletion and dropping now-orphaned
punctuation is allowed. Everything else must be verbatim.
Output the cleaned message only."""

# Appended when a first pass violates the deletion-only invariant.
RETRY_SUFFIX = """

Your previous answer broke the rule: {reason}.
Produce the cleaned message using DELETIONS ONLY. Every word you output must
already appear in the input, in the same order."""

GENERATION_CATEGORIES = [
    ("filler_removal", "FILLER WORD REMOVAL — Spanish and English fillers at start, middle, end of sentences. Include passthrough cases."),
    ("cross_sentence", "CROSS-SENTENCE CORRECTIONS — corrections that span a period/sentence boundary: 'X. No, Y'"),
    ("nested_corrections", "NESTED AND COMPLEX CORRECTIONS — multiple corrections in one sentence, o sea + no perdón chains"),
    ("realistic_long", "LONG REALISTIC MESSAGES (3-5 sentences) with corrections embedded naturally in medical, business, casual contexts"),
    ("edge_cases", "EDGE CASES — 'no' that isn't a correction, passthrough, very short messages, numbers, names, emotions"),
]


def generate_batch(category: str, description: str, count: int, api_key: str) -> list[dict]:
    prompt = f"""Generate {count} training pairs for a speech transcription cleaner.
Category: {description}
Spanish (70%) and English (30%).
Format each as {{"input": "...", "output": "..."}}"""

    payload = {
        "model": "google/gemini-3-flash-preview",
        "messages": [
            {"role": "system", "content": "Generate training data for NLP models."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 1.0,
        "max_tokens": 16000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "data",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "examples": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "input": {"type": "string"},
                                    "output": {"type": "string"},
                                },
                                "required": ["input", "output"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["examples"],
                    "additionalProperties": False,
                },
            },
        },
    }

    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}",
         "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=120,
    )
    data = json.loads(r.stdout)
    return json.loads(data["choices"][0]["message"]["content"])["examples"]


def _ask_teacher(raw: str, system_prompt: str, api_key: str) -> str:
    payload = {
        "model": "google/gemini-3-flash-preview",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw},
        ],
        "temperature": 0.3,
        "max_tokens": 2000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "c",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"cleaned_text": {"type": "string"}},
                    "required": ["cleaned_text"],
                    "additionalProperties": False,
                },
            },
        },
    }

    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}",
         "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=30,
    )
    resp = json.loads(r.stdout)
    return json.loads(resp["choices"][0]["message"]["content"])["cleaned_text"]


def validate_example(example: dict, api_key: str) -> dict | None:
    """Relabel an example with the teacher, enforcing the deletion-only invariant.

    The teacher paraphrases if left unconstrained — that is how labels
    contradicting "Never rephrase. Never add words." entered earlier datasets.
    One corrective retry, then drop the pair rather than ship a bad label.
    """
    raw = example["input"]
    cleaned = _ask_teacher(raw, SYSTEM_PROMPT, api_key)
    if is_deletion_only(raw, cleaned):
        return {"input": raw, "output": cleaned}

    extra = added_words(raw, cleaned)
    reason = (
        f"it introduced words that are not in the input ({', '.join(extra)})"
        if extra
        else "it reordered words from the input"
    )
    cleaned = _ask_teacher(raw, SYSTEM_PROMPT + RETRY_SUFFIX.format(reason=reason), api_key)
    if is_deletion_only(raw, cleaned):
        return {"input": raw, "output": cleaned}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200, help="Total examples to generate")
    parser.add_argument("--output", default="training_data_new.json")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    parser.add_argument("--merge-with", help="Existing dataset to merge with")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: Set OPENROUTER_KEY or pass --api-key")
        sys.exit(1)

    per_category = args.count // len(GENERATION_CATEGORIES)
    all_examples = []

    for cat_name, cat_desc in GENERATION_CATEGORIES:
        print(f"Generating {per_category} examples for '{cat_name}'...")
        examples = generate_batch(cat_name, cat_desc, per_category, args.api_key)
        print(f"  Got {len(examples)} examples")
        all_examples.extend(examples)
        time.sleep(1)

    print(f"\nValidating {len(all_examples)} examples through Gemini teacher...")
    validated = []
    dropped = []
    for i, ex in enumerate(all_examples):
        try:
            result = validate_example(ex, args.api_key)
        except Exception:
            # Network/parse failure: fall back to the generator's own label, but
            # only if it already satisfies the invariant.
            result = ex if is_deletion_only(ex["input"], ex["output"]) else None
        if result is None:
            dropped.append(ex["input"])
        else:
            validated.append(result)
        if (i + 1) % 50 == 0:
            print(f"  Validated {i+1}/{len(all_examples)} ({len(dropped)} dropped)")

    if dropped:
        print(f"\nDropped {len(dropped)} pairs that could not be labelled by deletion alone:")
        for raw in dropped[:10]:
            print(f"  - {raw[:100]}")
        if len(dropped) > 10:
            print(f"  ... and {len(dropped) - 10} more")

    # Merge if requested
    if args.merge_with and os.path.exists(args.merge_with):
        with open(args.merge_with) as f:
            prev = json.load(f)
        validated = prev + validated

    # Deduplicate
    seen = set()
    final = []
    for ex in validated:
        key = ex["input"].strip().lower()
        if key not in seen and ex["input"].strip() and ex["output"].strip():
            seen.add(key)
            final.append(ex)

    # Safety net: merged-in data may predate the invariant.
    offenders = [ex for ex in final if not is_deletion_only(ex["input"], ex["output"])]
    if offenders:
        print(f"\nERROR: {len(offenders)} pairs violate the deletion-only invariant:")
        for ex in offenders[:10]:
            print(f"  IN : {ex['input'][:100]}")
            print(f"  OUT: {ex['output'][:100]}")
        print("\nRun scripts/audit_dataset.py on the merged file and repair them first.")
        sys.exit(1)

    with open(args.output, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(final)} unique examples to {args.output}")


if __name__ == "__main__":
    main()
