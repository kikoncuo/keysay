#!/usr/bin/env python3
"""Tests for the corrector's label invariant and the disfluency gate.

Run: python3 scripts/test_corrector_rules.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from keysay.llm.gate import needs_correction  # noqa: E402
from label_invariants import added_words, is_deletion_only, tokens  # noqa: E402

failures = []


def check(name, got, want):
    if got != want:
        failures.append(f"{name}: got {got!r}, want {want!r}")


# --- deletion-only invariant ------------------------------------------------
# Pure deletion is the whole contract.
check("delete filler", is_deletion_only("I um think so", "I think so"), True)
check("delete retraction", is_deletion_only("Use the GET method, no, use POST.", "Use POST."), True)
check("identity", is_deletion_only("Hola qué tal", "Hola qué tal"), True)
check("empty output", is_deletion_only("um", ""), True)

# Recapitalisation and punctuation are exempt — removing a leading filler
# legitimately changes the case of the next word.
check("recapitalised", is_deletion_only("Eh... quería verte.", "Quería verte."), True)
check("dropped comma", is_deletion_only("Bueno, vale, sí", "sí"), True)

# The two ways a label can betray the contract.
check("added word", is_deletion_only("Trae dos botellas.", "Trae dos botellas ahora."), False)
check("reordered", is_deletion_only("Use the GET method, no, use POST.", "Use the POST method."), False)
check("digit substituted", is_deletion_only("in ten minutes", "in 10 minutes"), False)
check("added_words lists extras", added_words("Trae dos botellas.", "Trae dos botellas ahora."), ["ahora"])
check("added_words empty on reorder", added_words("a b c", "c b a"), [])

# --- gate: must fire on real disfluency -------------------------------------
for text in [
    "vale probando, no espera, quiero decir que está apagada",
    "So basically, like, we need to, um, update the server",
    "Llamé a las doce, no, a la una.",
    "I'll be there in ten minutes, actually, in twenty minutes.",
    "Trae dos botellas, no, mejor trae cuatro.",
    "meet at the park around noon or maybe one o'clock",
    "moving it to Room 105 instead",
]:
    check(f"gate fires: {text[:40]}", needs_correction(text), True)

# --- gate: may skip genuinely clean speech ----------------------------------
for text in [
    "Te mando el presupuesto actualizado esta tarde.",
    "The deployment finished without any errors.",
    "The server was down, so we postponed the demo.",
    "La reunión se ha movido al martes a las diez.",
]:
    check(f"gate skips: {text[:40]}", needs_correction(text), False)

check("gate on empty", needs_correction(""), False)
check("gate on whitespace", needs_correction("   "), False)

# --- gate safety property ---------------------------------------------------
# A miss ships an uncorrected disfluency; a false positive only costs a no-op
# model call. Enforce the asymmetry on the real corpus.
corpus = []
for name in ("train", "valid", "test", "passthrough_test"):
    path = os.path.join(os.path.dirname(__file__), "..", "dataset_v4", f"{name}.jsonl")
    if not os.path.exists(path):
        continue
    with open(path) as f:
        for line in f:
            if line.strip():
                msgs = json.loads(line)["messages"]
                corpus.append((
                    next(m["content"] for m in msgs if m["role"] == "user"),
                    next(m["content"] for m in msgs if m["role"] == "assistant"),
                ))

if corpus:
    needs = [(r, c) for r, c in corpus if tokens(r) != tokens(c)]
    missed = [r for r, _ in needs if not needs_correction(r)]
    check(f"gate misses no disfluency in {len(needs)} corpus examples", missed, [])

    bad_labels = [(r, c) for r, c in corpus if not is_deletion_only(r, c)]
    check(f"corpus labels are all deletion-only ({len(corpus)} pairs)", bad_labels, [])
else:
    print("WARNING: dataset_v4 not found, corpus properties not checked")

# --- report -----------------------------------------------------------------
if failures:
    print(f"FAILED ({len(failures)}):")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print(f"All checks passed ({len(corpus)} corpus pairs verified).")
