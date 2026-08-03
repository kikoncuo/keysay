"""Tests for Config.apply_replacements (word-boundary substitution).

The bug this pins down: plain str.replace made every replacement a substring
replacement, so the rule Luis→Lluis corrupted "Luisa" into "Lluisa".

Run: python3 tests/test_replacements.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.config import Config


def _apply(text, replacements):
    cfg = Config(replacements=[list(p) for p in replacements])
    return cfg.apply_replacements(text)


# --- the reported bug ------------------------------------------------------

def test_rule_does_not_corrupt_longer_word():
    assert _apply("Luisa and Luis came", [("Luis", "Lluis")]) == "Luisa and Lluis came"


def test_rule_does_not_match_as_suffix():
    # find side sitting at the END of a longer word must not match either.
    assert _apply("Aluis is not Luis", [("Luis", "Lluis")]) == "Aluis is not Lluis"


def test_whole_word_is_replaced_everywhere_it_stands_alone():
    assert _apply("Luis, Luis and Luis", [("Luis", "Lluis")]) == "Lluis, Lluis and Lluis"


# --- accents ---------------------------------------------------------------

def test_accented_replace_side():
    assert _apply("hola jose", [("jose", "José")]) == "hola José"


def test_accented_letters_stay_inside_the_word():
    # Unicode \w: "José" must not be seen as ending after "Jos", and "josefa"
    # must not match the rule for "jose".
    assert _apply("jose and josefa", [("jose", "José")]) == "José and josefa"


def test_accented_find_side():
    assert _apply("dile a María", [("María", "Maria")]) == "dile a Maria"


def test_accented_find_side_not_matched_inside_word():
    assert _apply("Marías y María", [("María", "Maria")]) == "Marías y Maria"


# --- multiple rules --------------------------------------------------------

def test_multiple_rules_applied_in_order():
    rules = [("Luis", "Lluis"), ("jose", "José")]
    assert _apply("Luis and jose", rules) == "Lluis and José"


def test_rules_can_chain_because_order_is_preserved():
    # Order-dependent chaining is pre-existing semantics and is kept: the
    # first rule's output is the second rule's input.
    assert _apply("aaa", [("aaa", "bbb"), ("bbb", "ccc")]) == "ccc"


def test_later_rule_does_not_touch_substring_of_earlier_output():
    # Before the fix, ("Luis","Lluis") then ("Lluis","X") also rewrote
    # anything containing the substring. Boundaries keep each rule honest.
    assert _apply("Luisa Luis", [("Luis", "Lluis"), ("Lluis", "L.")]) == "Luisa L."


# --- degenerate rule lists -------------------------------------------------

def test_empty_rules_returns_text_unchanged():
    assert _apply("nothing to do here", []) == "nothing to do here"


def test_empty_find_side_is_ignored():
    assert _apply("keep me", [("", "X")]) == "keep me"


def test_malformed_pairs_are_ignored():
    assert _apply("keep me", [["only-one"], ["a", "b", "c"]]) == "keep me"


def test_empty_replace_side_deletes_the_word():
    assert _apply("say foo now", [("foo", "")]) == "say  now"


def test_empty_text():
    assert _apply("", [("Luis", "Lluis")]) == ""


# --- punctuation and position ----------------------------------------------

def test_find_adjacent_to_punctuation():
    assert _apply("hi Luis, are you there? Luis!", [("Luis", "Lluis")]) == (
        "hi Lluis, are you there? Lluis!"
    )


def test_find_in_quotes_and_parens():
    assert _apply('"Luis" (Luis)', [("Luis", "Lluis")]) == '"Lluis" (Lluis)'


def test_find_at_start_of_text():
    assert _apply("Luis is here", [("Luis", "Lluis")]) == "Lluis is here"


def test_find_at_end_of_text():
    assert _apply("it was Luis", [("Luis", "Lluis")]) == "it was Lluis"


def test_find_is_the_whole_text():
    assert _apply("Luis", [("Luis", "Lluis")]) == "Lluis"


def test_find_across_a_line_break():
    assert _apply("call\nLuis\nnow", [("Luis", "Lluis")]) == "call\nLluis\nnow"


def test_hyphenated_neighbour_is_not_a_boundary_match():
    # "-" is not a word character, so "Luis-Miguel" contains a standalone
    # "Luis" token by this definition. Documenting the behaviour, not an
    # accident: a hyphen is where ASR splits names too.
    assert _apply("Luis-Miguel", [("Luis", "Lluis")]) == "Lluis-Miguel"


# --- rules that are not plain words ----------------------------------------

def test_find_side_with_regex_metacharacters_is_literal():
    assert _apply("i like c++ a lot", [("c++", "C++")]) == "i like C++ a lot"
    assert _apply("axb stays, a.b goes", [("a.b", "X")]) == "axb stays, X goes"


def test_find_side_starting_with_non_word_char_still_matches():
    # \b would make this unmatchable; the lookarounds do not.
    assert _apply("ping @luis now", [("@luis", "@lluis")]) == "ping @lluis now"


def test_replace_side_with_backslashes_is_literal():
    # re.sub would otherwise read \1 / \g<0> in the replacement as escapes.
    assert _apply("path here", [("path", r"C:\1\g<0>")]) == r"C:\1\g<0> here"


def test_multiword_find_side():
    assert _apply("call maria lopez today", [("maria lopez", "María López")]) == (
        "call María López today"
    )


def test_case_sensitivity_is_preserved():
    # Semantics unchanged from the str.replace version: case-sensitive.
    assert _apply("luis and Luis", [("Luis", "Lluis")]) == "luis and Lluis"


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
