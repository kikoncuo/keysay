"""Tests for the substitution-rule derivation engine (keysay/autolearn/learner.py).

The 25 cases in the first four sections are the contract for the six safety
gates (punctuation-only, insert/delete, rewrite, idempotence, stopword/short
find, collision handling) and are kept verbatim from the prototype suite.

Run: python3 tests/test_autolearn_learner.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.autolearn.learner import (
    apply_rules,
    classify_rule,
    derive_rules,
    merge_rules,
    rule_kind,
)


# --- required cases --------------------------------------------------------

def test_single_word_replaced():
    assert derive_rules("tell Luis about it", "tell Lluis about it") == [
        ("Luis", "Lluis")
    ]


def test_accent_case_fix():
    assert derive_rules("hola jose", "hola José") == [("jose", "José")]


def test_multi_word_name_learns_per_word_rules():
    # Policy: per-word rules (see learner.py header) — both words learned.
    rules = derive_rules("call maria lopez", "call María López")
    assert rules == [("maria", "María"), ("lopez", "López")]


def test_punctuation_only_edit_learns_nothing():
    assert derive_rules("hola que tal", "hola, que tal!") == []
    assert derive_rules("send it now", "send it now.") == []
    assert derive_rules("ok - fine", "ok, fine") == []


def test_word_deleted_learns_nothing():
    assert derive_rules("call me tomorrow maybe", "call me tomorrow") == []


def test_word_inserted_learns_nothing():
    assert derive_rules("call me tomorrow", "call me early tomorrow") == []


def test_mixed_replacement_and_deletion_learns_nothing():
    # Rule set can't fully explain the edit -> refuse (idempotence gate).
    assert derive_rules(
        "tell Luis about it maybe", "tell Lluis about it"
    ) == []


def test_heavy_rewrite_learns_nothing():
    assert derive_rules(
        "tell Luis about the meeting tomorrow",
        "actually forget it, ping the design team instead",
    ) == []


def test_word_swapped_for_unrelated_word_learns_nothing():
    # "Luis" -> "Marketing" is a content change, not a transcription fix.
    assert derive_rules("tell Luis about it", "tell Marketing about it") == []


def test_new_sentence_typed_after_ours_learns_nothing():
    assert derive_rules(
        "see you at five",
        "see you at five. Also bring the charger please",
    ) == []


def test_empty_and_identical():
    assert derive_rules("", "whatever") == []
    assert derive_rules("hola", "") == []
    assert derive_rules("same text here", "same text here") == []


# --- idempotence: rules reproduce the edit for accepted cases --------------

def test_idempotence_accepted_cases():
    cases = [
        ("tell Luis about it", "tell Lluis about it"),
        ("hola jose", "hola José"),
        ("call maria lopez", "call María López"),
        ("ping Luis and maria lopez today", "ping Lluis and María López today"),
    ]
    for pasted, later in cases:
        rules = derive_rules(pasted, later)
        assert rules, f"expected rules for {pasted!r} -> {later!r}"
        assert apply_rules(pasted, rules) == later, (
            f"rules {rules} do not reproduce {later!r} from {pasted!r}"
        )


def test_ambiguous_same_word_edited_inconsistently():
    # "luis" fixed in one spot but left alone in another: a global rule
    # would corrupt the second occurrence -> refuse.
    assert derive_rules(
        "luis said luis will come", "Lluis said luis will come"
    ) == []


# --- collision with existing replacements ----------------------------------

def test_collision_same_find_different_replace_is_update():
    existing = [["Luis", "Luís"], ["foo", "bar"]]
    assert classify_rule(("Luis", "Lluis"), existing) == "update"

    merged, actions = merge_rules(existing, [("Luis", "Lluis")])
    assert actions == [(("Luis", "Lluis"), "update")]
    assert merged == [["Luis", "Lluis"], ["foo", "bar"]]  # in place, no dup


def test_collision_same_find_same_replace_is_duplicate():
    existing = [["Luis", "Lluis"]]
    assert classify_rule(("Luis", "Lluis"), existing) == "duplicate"
    merged, actions = merge_rules(existing, [("Luis", "Lluis")])
    assert actions == [(("Luis", "Lluis"), "duplicate")]
    assert merged == [["Luis", "Lluis"]]


def test_fresh_rule_is_new_and_appended():
    merged, actions = merge_rules([["foo", "bar"]], [("jose", "José")])
    assert actions == [(("jose", "José"), "new")]
    assert merged == [["foo", "bar"], ["jose", "José"]]


# --- safety guard: short words and stopwords -------------------------------

def test_never_learn_short_find_side():
    # "so" -> "sö" is < 3 chars: too dangerous as a global rule.
    assert derive_rules("do it so fast", "do it sö fast") == []


def test_never_learn_english_stopword():
    assert derive_rules("pass the salt", "pass thee salt") == []


def test_never_learn_spanish_stopword():
    # "el" -> "él" is a legit fix in context, but as a global replacement it
    # would corrupt every article in every future transcription.
    assert derive_rules("dile el que venga", "dile él que venga") == []


def test_stopword_guard_is_case_insensitive():
    assert derive_rules("The plan is ready", "Thee plan is ready") == []


def test_guard_drops_stopword_rule_but_keeps_safe_one():
    # Edit fixes both "Luis"->"Lluis" and "it"->"It". The full candidate set
    # explains the edit (idempotence gate passes), then the guard strips the
    # stopword rule; the safe rule is still learned.
    assert derive_rules("tell Luis about it", "tell Lluis about It") == [
        ("Luis", "Lluis")
    ]


def test_safe_rule_survives_next_to_guard_logic():
    # A normal 4-letter name is fine.
    assert derive_rules("ask ana first", "ask Ana first") == [("ana", "Ana")]


# --- apply_replacements finding: substring injection risk ------------------

def test_apply_replacements_injection_risk():
    """The bug that made apply_rules necessary: Config.apply_replacements
    used to do plain str.replace, so a learned rule hit substrings of other
    words. Config now delegates to apply_rules; the old logic is inlined here
    to keep the regression visible."""

    def config_apply(text, replacements):  # the old logic from config.py
        for pair in replacements:
            if len(pair) == 2 and pair[0]:
                text = text.replace(pair[0], pair[1])
        return text

    rules = [["Luis", "Lluis"]]
    # Old behavior corrupted "Luisa":
    assert config_apply("Luisa and Luis came", rules) == "Lluisa and Lluis came"
    # Boundary-safe behavior does not:
    assert apply_rules("Luisa and Luis came", rules) == "Luisa and Lluis came"


def test_apply_rules_boundary_with_accents():
    # Unicode \w keeps accented letters inside the word: "José" must not be
    # treated as ending at "Jos", and "Josefa" must not match "jose".
    rules = [["jose", "José"]]
    assert apply_rules("jose and josefa", rules) == "José and josefa"


def test_apply_rules_no_regex_injection_from_rule_text():
    # find/replace containing regex metacharacters must be treated literally.
    rules = [["c++", "C++"], ["a.b", "X"]]
    assert apply_rules("i like c++ a lot", rules) == "i like C++ a lot"
    assert apply_rules("axb stays, a.b goes", rules) == "axb stays, X goes"


# --- rule routing: formatting vs respell -----------------------------------

def test_rule_kind_respell():
    # Folded forms differ: the ASR does not know this spelling, so the fix
    # also belongs in the ASR context words.
    assert rule_kind("Luis", "Lluis") == "respell"


def test_rule_kind_accent_is_formatting():
    assert rule_kind("jose", "José") == "formatting"


def test_rule_kind_case_is_formatting():
    assert rule_kind("word", "Word") == "formatting"


def test_rule_kind_accent_removal_is_formatting():
    # Direction does not matter: dropping an accent is still a formatting fix.
    assert rule_kind("café", "cafe") == "formatting"


def test_rule_kind_case_and_accent_together_is_formatting():
    assert rule_kind("jose", "JOSÉ") == "formatting"


def test_rule_kind_matches_derived_rules():
    # The routing decision is taken on the rules derive_rules actually emits.
    assert [rule_kind(f, r) for f, r in
            derive_rules("tell Luis about it", "tell Lluis about it")] == ["respell"]
    assert [rule_kind(f, r) for f, r in
            derive_rules("call maria lopez", "call María López")] == [
        "formatting", "formatting"
    ]


# --- config delegates to this module ---------------------------------------

def test_config_apply_replacements_delegates_here():
    """One word-boundary implementation: Config must not carry a second one
    that can drift from the learner's idempotence check."""
    from keysay.config import Config

    rules = [["Luis", "Lluis"], ["jose", "José"]]
    text = "Luisa told Luis and jose about c++"
    assert Config(replacements=rules).apply_replacements(text) == apply_rules(
        text, rules
    )


# --- plain runner ----------------------------------------------------------

if __name__ == "__main__":
    import traceback

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
