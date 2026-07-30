"""Tests for where a learned rule ends up: keysay/autolearn/commit.py.

commit_rule is pure (Config in → Config out), so none of this writes a file,
starts a thread or needs Qt. What is under test is the routing policy —
which rules reach the ASR context words, which only ever become replacements —
and the bookkeeping that keeps the learned list bounded.

Run: python3 tests/test_autolearn_commit.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.autolearn.commit import LEARNED_CAP, commit_rule
from keysay.config import Config


def _cfg(**kw) -> Config:
    return Config(**kw)


# --- routing by rule kind --------------------------------------------------

def test_respell_saves_a_replacement_and_an_asr_context_word():
    # The ASR does not know this spelling, so the corrected form is worth
    # feeding back into recognition itself.
    after = commit_rule(_cfg(), "Luis", "Lluis")
    assert after.learned_replacements == [["Luis", "Lluis"]]
    assert after.context_words == ["Lluis"]


def test_formatting_saves_a_replacement_only():
    # The model already produced this word; only the accent is wrong, so a
    # context word cannot teach it anything.
    after = commit_rule(_cfg(), "jose", "José")
    assert after.learned_replacements == [["jose", "José"]]
    assert after.context_words == []


def test_case_only_fix_is_formatting_too():
    after = commit_rule(_cfg(), "keysay", "Keysay")
    assert after.learned_replacements == [["keysay", "Keysay"]]
    assert after.context_words == []


def test_accent_removal_is_still_formatting():
    # Folding is symmetric: dropping an accent is the same kind of fix as
    # adding one.
    after = commit_rule(_cfg(), "café", "cafe")
    assert after.context_words == []


# --- context words ---------------------------------------------------------

def test_context_word_is_not_duplicated_when_the_same_rule_is_relearned():
    after = commit_rule(_cfg(), "Luis", "Lluis")
    after = commit_rule(after, "Luis", "Lluis")
    assert after.context_words == ["Lluis"]
    assert after.learned_replacements == [["Luis", "Lluis"]]


def test_context_word_already_typed_by_the_user_is_not_duplicated():
    after = commit_rule(_cfg(context_words=["Lluis", "Omniloy"]), "Luis", "Lluis")
    assert after.context_words == ["Lluis", "Omniloy"]


def test_existing_context_words_are_kept_and_the_new_one_appended():
    after = commit_rule(_cfg(context_words=["Omniloy"]), "Luis", "Lluis")
    assert after.context_words == ["Omniloy", "Lluis"]


def test_a_corrected_respell_adds_the_new_word_and_leaves_the_old_one():
    # We cannot tell whether the earlier word is still wanted elsewhere, and a
    # stray context word only biases recognition — it does not rewrite text.
    after = commit_rule(_cfg(), "Luis", "Lluis")
    after = commit_rule(after, "Luis", "Lluís")
    assert after.context_words == ["Lluis", "Lluís"]


# --- collisions ------------------------------------------------------------

def test_relearning_the_same_find_updates_in_place():
    after = commit_rule(_cfg(), "Luis", "Lluis")
    after = commit_rule(after, "Luis", "Lluís")
    assert after.learned_replacements == [["Luis", "Lluís"]]


def test_update_keeps_its_position_and_evicts_nothing():
    cfg = _cfg(learned_replacements=[["a1", "b1"], ["Luis", "Lluis"], ["a2", "b2"]])
    after = commit_rule(cfg, "Luis", "Lluís")
    assert after.learned_replacements == [
        ["a1", "b1"], ["Luis", "Lluís"], ["a2", "b2"]
    ]


def test_a_learned_rule_never_touches_the_users_own_replacements():
    cfg = _cfg(replacements=[["Luis", "Louis"]])
    after = commit_rule(cfg, "Luis", "Lluis")
    assert after.replacements == [["Luis", "Louis"]]
    assert after.learned_replacements == [["Luis", "Lluis"]]


# --- cap -------------------------------------------------------------------

def test_cap_evicts_the_oldest_rule_first():
    cfg = _cfg(learned_replacements=[[f"w{i}", f"W{i}"] for i in range(LEARNED_CAP)])
    after = commit_rule(cfg, "new", "New")
    assert len(after.learned_replacements) == LEARNED_CAP
    assert after.learned_replacements[0] == ["w1", "W1"], "oldest was not evicted"
    assert after.learned_replacements[-1] == ["new", "New"]


def test_exactly_at_the_cap_nothing_is_evicted():
    cfg = _cfg(
        learned_replacements=[[f"w{i}", f"W{i}"] for i in range(LEARNED_CAP - 1)]
    )
    after = commit_rule(cfg, "new", "New")
    assert len(after.learned_replacements) == LEARNED_CAP
    assert after.learned_replacements[0] == ["w0", "W0"]


def test_updating_an_existing_rule_at_the_cap_evicts_nothing():
    cfg = _cfg(learned_replacements=[[f"w{i}", f"W{i}"] for i in range(LEARNED_CAP)])
    after = commit_rule(cfg, "w0", "ZERO")
    assert len(after.learned_replacements) == LEARNED_CAP
    assert after.learned_replacements[0] == ["w0", "ZERO"]
    assert after.learned_replacements[-1] == [f"w{LEARNED_CAP - 1}",
                                              f"W{LEARNED_CAP - 1}"]


# --- purity ----------------------------------------------------------------

def test_the_config_passed_in_is_never_mutated():
    """An open Settings dialog holds the old object; it must not see a rule
    appear underneath it, and must not be able to write ours back out."""
    cfg = _cfg(learned_replacements=[["a", "b"]], context_words=["Omniloy"])
    before_rules = [list(p) for p in cfg.learned_replacements]
    before_words = list(cfg.context_words)
    after = commit_rule(cfg, "Luis", "Lluis")
    assert cfg.learned_replacements == before_rules
    assert cfg.context_words == before_words
    assert after is not cfg


def test_other_settings_survive_the_commit():
    cfg = _cfg(language="Spanish", vlm_enabled=True, hotkey_keycode=61)
    after = commit_rule(cfg, "Luis", "Lluis")
    assert after.language == "Spanish"
    assert after.vlm_enabled is True
    assert after.hotkey_keycode == 61


# --- what the saved rule then does -----------------------------------------

def test_a_saved_rule_is_applied_to_the_next_transcription():
    after = commit_rule(_cfg(), "Luis", "Lluis")
    assert after.apply_replacements("tell Luis about it") == "tell Lluis about it"


def test_a_saved_rule_respects_word_boundaries():
    after = commit_rule(_cfg(), "Luis", "Lluis")
    assert after.apply_replacements("Luisa called Luis") == "Luisa called Lluis"


def test_manual_rules_win_over_learned_ones_for_the_same_word():
    cfg = _cfg(replacements=[["Luis", "Louis"]])
    after = commit_rule(cfg, "Luis", "Lluis")
    assert after.apply_replacements("tell Luis") == "tell Louis"


def test_learned_rules_survive_a_save_and_load_round_trip():
    import json
    import tempfile

    after = commit_rule(_cfg(), "Luis", "Lluis")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "config.json")
        from dataclasses import asdict
        with open(path, "w") as f:
            json.dump(asdict(after), f)
        with open(path) as f:
            data = json.load(f)
    reloaded = Config(
        **{k: v for k, v in data.items() if k in Config.__dataclass_fields__}
    )
    assert reloaded.learned_replacements == [["Luis", "Lluis"]]
    assert reloaded.context_words == ["Lluis"]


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
