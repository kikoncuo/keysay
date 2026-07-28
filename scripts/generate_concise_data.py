#!/usr/bin/env python3
"""Generate training data for rambling dictation -> concise message.

Distinct from the corrector, which is deletion-only. This task rewrites: it
reorders clauses, adds function words, converts meta-narration into direct
address. That freedom is what makes it useful and also what makes it dangerous,
because a rewriting model can invent facts the speaker never said.

Every generated pair is checked against concise_invariants: a pair is rejected
if the output introduces a person, company or place that is not in the input, or
invents a deadline where the speaker gave no temporal anchor at all. Names are
never respelled — a model cannot know the correct spelling of a proper noun, and
one trained to "fix" them will corrupt correct ones. Name corrections belong in
keysay's per-user replacement list.

Prompt instructions alone are not sufficient for this teacher: it ignored an
explicit passthrough category before, and reverted a filler-labelling rule after
it was spelled out. Structural rejection is what actually holds.

Usage:
    python3 scripts/generate_concise_data.py --count 800 --output concise_v1.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from audit_corrections import kept_retraction  # noqa: E402
from concise_invariants import check, compression, relay_preserved, relay_target  # noqa: E402

MODEL = "google/gemini-3-flash-preview"  # override with --model

STYLE = """The INPUT is raw speech-to-text of somebody rambling into a dictation
button. Make it sound like real dictation, not written prose:
- no capitalisation at the start most of the time, little or no punctuation
- repeated words ("the the the", "que que"), filler (um, eh, vale, bueno, o sea,
  so, like), meta-narration ("I wanted to tell X that...", "lo que quiero decir es")
- thinking aloud, trailing off, circling back
- 20-90 words. Most should be 25-50.
- LANGUAGE_MIX. Never translate; one language per example.

The OUTPUT is the message they actually meant to send: short, direct, ready to
paste into WhatsApp or Slack."""

RULES = """RULES for the concise output — these are strict:

ALLOWED, and expected:
- reorder and restructure freely; lead with the actual request
- add function words and politeness: "Please", "Hey Laura!", "Could you"
- turn meta-narration into direct address:
  "I wanted to tell Laura to review the pr" -> "Hey Laura! Please review the PR"
- collapse repetition, drop hedges and thinking-aloud
- normalise acronyms (pr -> PR, api -> API) and numerals (seis y cuarto -> 6:15)
- fix grammar and agreement

FORBIDDEN — a pair breaking any of these is useless:
- NEVER invent a person, company, product or place not in the input
- NEVER invent a deadline, date or quantity the speaker did not give.
  "when you can" must NOT become "by Friday".
- NEVER drop a fact the speaker stated (a name, number, date, place)
- NEVER change the spelling of a name. If the input says "Luis", the output says
  "Luis" — never "Lluis". The model cannot know which is correct.
- NEVER answer, comment on, or add information to the message. Only restate it.
- NEVER change WHO the message is addressed to. This distinction is critical:
    "quería decirle a Carmen que..." / "I wanted to tell Carmen that..."
      -> the speaker is composing a message FOR Carmen.
         Direct address is correct: "Carmen, ..." / "Hey Carmen! ..."
    "dile a Carmen que..." / "tell Carmen that..." / "ask Carmen to..."
      -> the speaker is talking to SOMEBODY ELSE and asking them to pass it on.
         The message belongs to that person, NOT to Carmen. KEEP THE RELAY:
         "Dile a Carmen que he dejado las llaves en el mueble de la entrada."
         Writing "Carmen, he dejado las llaves..." sends it to the wrong person.

Aim for roughly 40-60% of the original length, but never at the cost of a fact."""

CATEGORIES = [
    ("meta_narration", 2,
     "Speaker narrates their intention before saying it: 'I wanted to tell X that...', "
     "'lo que quiero decirle a X es que...'. Output addresses the person directly."),
    ("repetition_loop", 1,
     "Heavy word repetition and stalling while the speaker thinks: 'the the the', "
     "'que que', 'I I'. Output states it once, cleanly."),
    ("buried_lede", 2,
     "The speaker gives background for most of the utterance and the actual request "
     "arrives at the very end. Output LEADS with the request, background after or dropped."),
    ("multi_topic", 1,
     "Two or three unrelated asks in one ramble. Output lists them compactly."),
    # Weight 3, not 1. At weight 1 this landed at 3.8% of the corpus and the
    # trained model kept retracted values: "no espera" appeared in 10 of 2,715
    # inputs, and `espera` is ambiguous (correction cue vs the verb "wait"), so
    # ten examples cannot disambiguate it. Relay handling reached 100% at 25%
    # coverage; corrections need comparable representation.
    ("ramble_with_correction", 3,
     "A rambling message containing a self-correction of a number, day, time or "
     "name. The output keeps ONLY the corrected value and drops the retracted one "
     "entirely.\n"
     "Spread the retraction cue evenly across ALL of these — do not default to "
     "'actually' and 'no perdón':\n"
     "  Spanish: 'no espera', 'no perdón', 'no mejor', 'espera no', 'mejor dicho', "
     "'o sea no', 'perdona', 'digo'\n"
     "  English: 'no wait', 'wait no', 'no sorry', 'sorry I mean', 'actually', "
     "'or rather', 'make it', 'scratch that'\n"
     "Vary what is corrected: quantities, times, weekdays, dates, prices, names, "
     "places, file or PR numbers. Some should correct twice in a row "
     "('cinco no siete no perdón ocho').\n"
     "CRITICAL: the retracted value must NOT appear anywhere in the output."),
    ("relay_message", 2,
     "The speaker is messaging one person and asking them to pass something to a "
     "third party: 'oye dile a Carmen que...', 'tell Marcos that...', 'pregúntale a "
     "Ana si...'. The output MUST keep the relay ('Dile a Carmen que...') and must "
     "NOT open by addressing the third party. Mix in some inputs that use "
     "'quería decirle a X' instead, where direct address IS correct, so the two are "
     "clearly distinguished."),
    ("already_tight", 2,
     "The speaker was already brief and clear. Output is the SAME message, at most "
     "lightly repunctuated or numerals normalised. Do NOT compress further, do not "
     "drop anything, do not add a greeting. This teaches restraint."),
]

# already_tight is requested as bare messages, never as pairs. Asked for a pair
# the teacher compresses anyway — it kept 6 of 40 under an explicit instruction
# not to shorten. Generating only the message and setting output := input in
# code makes the no-compression contract impossible to violate. Same fix as the
# corrector's passthrough category needed.
MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
    "additionalProperties": False,
}

# Worked examples per category. Demonstrations constrain this teacher better
# than rules do: four separate instructions in this pipeline were followed only
# partially, while structural enforcement always held. Few-shot sits between —
# it lowers the error rate before rejection has to.
#
# These are authored specifically for the prompt and are deliberately NOT drawn
# from concise_scenarios.py. Reusing eval items here would leak the held-out set
# into training through the generator.
FEWSHOT = {
    "meta_narration": [
        ("um so I wanted to tell Nadia that the invoice for march never arrived and "
         "I need it before I can close the books",
         "Hey Nadia! The March invoice never arrived — I need it to close the books."),
        ("bueno quería decirle a Rubén que el coche ya está listo en el taller "
         "y que puede pasar a recogerlo cuando quiera",
         "Rubén, el coche ya está listo en el taller, puedes pasar a recogerlo cuando quieras."),
    ],
    "repetition_loop": [
        ("can you can you check whether the the invoice went out to to Nadia yesterday",
         "Can you check whether the invoice went out to Nadia yesterday?"),
        ("es que que el el pedido ese no no ha llegado todavía y y ya van cinco días",
         "El pedido todavía no ha llegado y ya van 5 días."),
    ],
    "buried_lede": [
        ("so I was going through the logs this morning and I saw a bunch of timeouts and "
         "then I checked the dashboard and anyway what I need is for you to restart the queue worker",
         "Can you restart the queue worker? I'm seeing timeouts in the logs this morning."),
        ("he estado mirando lo del curso y comparando precios y horarios y tal y al final "
         "lo que quería saber es si te apuntas conmigo en octubre",
         "¿Te apuntas al curso conmigo en octubre? He estado comparando precios y horarios."),
    ],
    "multi_topic": [
        ("okay two things the invoice needs resending and also we need to confirm "
         "the room for thursday",
         "Two things: resend the invoice, and confirm the room for Thursday."),
        ("necesito que hagas dos cosas manda el contrato a Pilar y reserva la sala para el jueves",
         "Dos cosas: manda el contrato a Pilar y reserva la sala para el jueves."),
    ],
    "ramble_with_correction": [
        ("book it for six people no wait eight people for friday at nine",
         "Book it for 8 people on Friday at 9."),
        ("necesito tres cajas no perdón cinco cajas para el almacén de Getafe",
         "Necesito 5 cajas para el almacén de Getafe."),
    ],
    # The critical distinction. Both shapes are shown together so the contrast is
    # explicit rather than inferred: who receives the message must not change.
    "relay_message": [
        ("oye dile a Nadia que la factura de marzo no ha llegado y que la reenvíe",
         "Dile a Nadia que la factura de marzo no ha llegado y que la reenvíe."),
        ("can you tell Rubén that the car is ready at the garage",
         "Can you tell Rubén the car is ready at the garage?"),
        ("pregúntale a Pilar si ha reservado la sala para el jueves",
         "Pregúntale a Pilar si ha reservado la sala para el jueves."),
        # Contrast: composing TO the person — direct address is correct here.
        ("quería decirle a Nadia que la factura de marzo no ha llegado",
         "Nadia, la factura de marzo no ha llegado."),
    ],
}


def fewshot_block(category):
    shots = FEWSHOT.get(category)
    if not shots:
        return ""
    lines = ["\nWORKED EXAMPLES — follow these exactly:"]
    for raw, out in shots:
        lines.append(f'\nSPOKEN:  {raw}\nMESSAGE: {out}')
    return "\n".join(lines) + "\n"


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


def call(messages, api_key, schema, max_tokens=16000, temperature=1.0, model=None):
    payload = {"model": model or MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens,
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "d", "strict": True, "schema": schema}}}
    r = subprocess.run(
        ["curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
         "-H", "Content-Type: application/json",
         "-H", f"Authorization: Bearer {api_key}", "-d", json.dumps(payload)],
        capture_output=True, text=True, timeout=180)
    d = json.loads(r.stdout)
    if "choices" not in d:
        raise RuntimeError(str(d)[:200])
    return json.loads(d["choices"][0]["message"]["content"])


TOPICS = ("messaging a partner, work requests, medical appointments, dictating "
          "instructions to a coding agent, errands, scheduling, travel, school. "
          "Use varied invented first names. Do not reuse sentence templates.")


def generate(category, description, count, api_key, language, model=None):
    mix = {"mixed": "Half Spanish (Spain, colloquial), half English.",
           "es": "EVERY example in Spanish (Spain, colloquial).",
           "en": "EVERY example in English."}[language]
    style = STYLE.replace("LANGUAGE_MIX", mix)
    if category == "already_tight":
        prompt = (
            f"Write {count} short, clear messages someone dictated by voice — the kind "
            f"you would send on WhatsApp or Slack with no editing needed.\n\n{mix}\n"
            "Each is ONE or TWO sentences, already direct and complete. No filler, no "
            "repetition, no rambling, no meta-narration. Do NOT produce before/after "
            "pairs; return the messages only.\n"
            f"Vary topic widely: {TOPICS}")
        msgs = call([{"role": "system", "content": "You write realistic dictated messages as JSON."},
                     {"role": "user", "content": prompt}], api_key, MESSAGE_SCHEMA, model=model)["messages"]
        return [{"input": m, "output": m} for m in msgs if m.strip()]
    prompt = (f"Generate {count} training pairs for a dictation-to-message rewriter.\n\n"
              f"CATEGORY: {description}\n\n{style}\n\n{RULES}\n"
              f"{fewshot_block(category)}\nVary topic widely: {TOPICS}")
    return call([{"role": "system", "content": "You produce NLP training data as JSON."},
                 {"role": "user", "content": prompt}], api_key, SCHEMA, model=model)["examples"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=800)
    ap.add_argument("--output", default="concise_v1.json")
    ap.add_argument("--language", default="mixed", choices=["mixed", "es", "en"])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--only", default=None,
                    help="Generate one category only, e.g. ramble_with_correction. "
                         "Lets a thin category be topped up without regenerating the "
                         "whole corpus.")
    ap.add_argument("--model", default=None, help="Override the teacher model")
    ap.add_argument("--max-ratio", type=float, default=0.95,
                    help="Reject rewrites longer than this fraction of the input")
    ap.add_argument("--api-key", default=os.environ.get("OPENROUTER_KEY"))
    args = ap.parse_args()
    if not args.api_key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENROUTER_KEY"):
                args.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")

    total_w = (next(w for n, w, _ in CATEGORIES if n == args.only)
               if args.only else sum(w for _, w, _ in CATEGORIES))
    unit = max(1, args.count // (total_w * args.rounds))
    kept, rejected = [], {"invented": 0, "dropped_name": 0, "readdressed": 0, "contract": 0}

    for rnd in range(args.rounds):
        for name, weight, desc in CATEGORIES:
            if args.only and name != args.only:
                continue
            try:
                batch = generate(name, desc, unit * weight, args.api_key, args.language, args.model)
            except Exception as exc:
                print(f"  {name}: failed ({str(exc)[:70]})")
                continue
            ok = []
            for e in batch:
                raw, out = e["input"].strip(), e["output"].strip()
                if not raw or not out:
                    continue
                v = check(raw, out)
                if not v["ok"]:
                    rejected["invented"] += 1
                    continue
                if v["dropped_names"]:
                    rejected["dropped_name"] += 1
                    continue
                if kept_retraction(raw, out):
                    # Carried the value the speaker retracted. Both values are in
                    # the input, so the entity check passes it.
                    rej_key = "kept_retraction"
                    rejected[rej_key] = rejected.get(rej_key, 0) + 1
                    continue
                if not relay_preserved(raw, out):
                    # Re-addressed a relay message to the third party. Every
                    # entity survives, so `check` cannot see this.
                    rejected["readdressed"] += 1
                    continue
                ratio = compression(raw, out)
                if name == "already_tight":
                    # Must not compress: a near-identical restatement only.
                    if ratio < 0.75:
                        rejected["contract"] += 1
                        continue
                elif ratio > args.max_ratio or ratio < 0.2:
                    # Barely shortened, or compressed so far it cannot still
                    # carry the message. The upper bound is deliberately loose:
                    # a rewrite that keeps every stated reason is longer than
                    # one that drops them, and dropping them is the worse error.
                    rejected["contract"] += 1
                    continue
                ok.append({"input": raw, "output": out, "category": name})
            kept += ok
            print(f"  r{rnd+1} {name:24} {len(ok):>3} kept / {len(batch)-len(ok):>3} rejected")
            time.sleep(1)

    seen, final = set(), []
    for e in kept:
        k = e["input"].strip().lower()
        if k not in seen:
            seen.add(k)
            final.append(e)

    bad = [e for e in final if not check(e["input"], e["output"])["ok"]
           or not relay_preserved(e["input"], e["output"])]
    assert not bad, bad[:2]
    with open(args.output, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    tight = [e for e in final if e["category"] == "already_tight"]
    ramble = [e for e in final if e["category"] != "already_tight"]
    print(f"\nSaved {len(final)} pairs to {args.output}")
    print(f"  rejected: {rejected['invented']} hallucinated, "
          f"{rejected['dropped_name']} dropped a name, "
          f"{rejected['readdressed']} re-addressed a relay, "
          f"{rejected['contract']} bad compression")
    if ramble:
        print(f"  compression: rambles {sum(compression(e['input'],e['output']) for e in ramble)/len(ramble):.0%}")
    if tight:
        print(f"               already-tight {sum(compression(e['input'],e['output']) for e in tight)/len(tight):.0%}"
              f"  ({len(tight)} = {len(tight)/len(final):.0%} of corpus)")


if __name__ == "__main__":
    main()
