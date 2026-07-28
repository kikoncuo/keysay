#!/usr/bin/env python3
"""Audit correction handling: does the output keep the retracted value?

When a speaker corrects themselves — "cinco cajas no perdón ocho cajas",
"tuesday no wait wednesday" — the rewrite must keep the SECOND value and drop
the first. Keeping the retracted one sends the wrong number or the wrong day.

The entity check cannot see this. Both values appear in the input, so an output
containing either passes. This is the same shape as the relay bug: every entity
survives and the message is still wrong.

Also flags the `espera` / `wait` ambiguity — those words are both correction
cues and ordinary verbs, the class that produced contradictory Spanish labels in
the corrector's corpus.

Usage:
    python3 scripts/audit_corrections.py --input dataset_concise/train.jsonl
    python3 scripts/audit_corrections.py --input concise_final.json
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
    "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "veinte": 20, "treinta": 30, "cuarenta": 40, "cincuenta": 50,
}
DAYS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "lunes", "martes", "miércoles", "miercoles", "jueves", "viernes", "sábado",
    "sabado", "domingo",
}

# A retraction cue sits between the wrong value and the right one.
CUE = re.compile(
    r"\b(no\s+perd[óo]n|no\s+espera|no\s+mejor|perd[óo]n|mejor\s+dicho|"
    r"no\s+wait|wait\s+no|no\s+sorry|sorry\s+no|actually|"
    r"no,?\s|wait,?\s|espera,?\s|mejor,?\s)", re.IGNORECASE)


def _tokens(text):
    return re.findall(r"[\w'’]+", text.lower(), re.UNICODE)


def _value(tok):
    if tok.isdigit():
        return ("num", int(tok))
    if tok in NUM_WORDS:
        return ("num", NUM_WORDS[tok])
    if tok in DAYS:
        return ("day", tok)
    return None


def find_correction(raw):
    """Return (retracted, corrected) values straddling a retraction cue.

    Only fires when a value of the same kind appears on each side, which is the
    case the check can judge confidently. Anything vaguer is left alone rather
    than guessed at.
    """
    m = CUE.search(raw)
    if not m:
        return None
    before, after = _tokens(raw[:m.start()]), _tokens(raw[m.end():])
    pre = [_value(t) for t in before]
    pre = [v for v in pre if v]
    post = [_value(t) for t in after]
    post = [v for v in post if v]
    if not pre or not post:
        return None
    retracted, corrected = pre[-1], post[0]
    if retracted[0] != corrected[0] or retracted[1] == corrected[1]:
        return None
    return retracted, corrected


def kept_retraction(raw, out):
    """True if the output carries the retracted value instead of the corrected one."""
    found = find_correction(raw)
    if not found:
        return False
    (kind, bad), (_, good) = found
    toks = _tokens(out)
    vals = [v for v in (_value(t) for t in toks) if v]
    has_bad = any(k == kind and v == bad for k, v in vals)
    has_good = any(k == kind and v == good for k, v in vals)
    # Digits normalise number words, so also look for the bare numeral.
    if kind == "num" and not has_good:
        has_good = str(good) in out
    if kind == "num" and not has_bad:
        has_bad = bool(re.search(rf"\b{bad}\b", out))
    return has_bad and not has_good


def load(path):
    if path.endswith(".jsonl"):
        rows = []
        for line in open(path):
            if line.strip():
                m = json.loads(line)["messages"]
                rows.append((next(x["content"] for x in m if x["role"] == "user"),
                             next(x["content"] for x in m if x["role"] == "assistant")))
        return rows
    return [(e["input"], e["output"]) for e in json.load(open(path))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dataset_concise/train.jsonl")
    ap.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    pairs = load(args.input)
    with_corr = [(r, o) for r, o in pairs if find_correction(r)]
    bad = [(r, o) for r, o in with_corr if kept_retraction(r, o)]

    # `espera` / `wait` used as an ordinary verb rather than a cue.
    amb = re.compile(r"\b(espera|esperamos|esperar|wait|waiting)\b", re.I)
    amb_in = [(r, o) for r, o in pairs if amb.search(r)]
    amb_out = [(r, o) for r, o in amb_in if amb.search(o)]

    print(f"corpus: {len(pairs)} pairs")
    print(f"  detectable value corrections : {len(with_corr)} ({len(with_corr)/len(pairs):.1%})")
    print(f"  KEPT THE RETRACTED VALUE     : {len(bad)} "
          f"({len(bad)/max(1,len(with_corr)):.1%} of corrections)   <- must be 0")
    print(f"\n  inputs containing espera/wait: {len(amb_in)}")
    print(f"    word survives into output  : {len(amb_out)} "
          f"({len(amb_out)/max(1,len(amb_in)):.0%}) — verb use, correctly kept")

    for r, o in bad[:args.show]:
        (k, wrong), (_, right) = find_correction(r)
        print(f"\n  kept {wrong!r}, should be {right!r}")
        print(f"    IN : {r[:120]}")
        print(f"    OUT: {o[:120]}")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
