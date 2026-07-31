"""Tests for the auto-learn slots in app.py: detect → offer → save/cancel/drop.

The slots are exercised on a bare KeysayApp instance built with __new__ — the
real __init__ opens a QApplication, a hotkey tap and three model loaders, none
of which this logic touches. The pill is a fake, so no widget is created and
nothing has to run on a Qt event loop.

Config.save and the journal are patched for the duration of each test: this
code's whole job is to write to the user's real config file and their real
journal, and a test that did that would be a bug report waiting to happen.

Run: python3 tests/test_autolearn_app_wiring.py
"""

import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QObject

import keysay.autolearn.journal as journal
from keysay.app import KeysayApp
from keysay.config import Config


class FakePill:
    """Records what app.py asked the pill to do."""

    def __init__(self):
        self.shown = []
        self.interrupted = 0

    def show_learned(self, find, replace):
        self.shown.append((find, replace))

    def interrupt_learned(self):
        self.interrupted += 1


class Harness:
    """A KeysayApp with only the attributes these slots read."""

    def __init__(self):
        self.app = KeysayApp.__new__(KeysayApp)
        # Initialize the QObject base only — KeysayApp.__init__ stays skipped
        # (see module docstring), but the slots under test emit signals
        # (_sig_learned_committed), and PyQt refuses to emit on an instance
        # whose QObject.__init__ never ran. With no connections the emit is a
        # no-op, which is exactly what the real app does when Settings is
        # closed.
        QObject.__init__(self.app)
        self.app._pending_rule = None
        self.app._autolearn_watcher = None
        self.app._config = Config()
        self.app._pill = FakePill()
        self.saves = 0
        self.journal = []


@contextlib.contextmanager
def _harness():
    h = Harness()
    real_append = journal.append_decision
    real_save = Config.save

    def fake_append(app, rules, decision, path=None):
        h.journal.append((app, [tuple(r) for r in rules], decision))

    def fake_save(_self):
        h.saves += 1

    journal.append_decision = fake_append
    Config.save = fake_save
    try:
        yield h
    finally:
        journal.append_decision = real_append
        Config.save = real_save


def _decisions(h):
    return [entry[2] for entry in h.journal]


# --- detection -------------------------------------------------------------

def test_a_derived_rule_is_offered_on_the_pill_and_journalled_as_detected():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Notes")
        assert h.app._pill.shown == [("Luis", "Lluis")]
        assert h.app._pending_rule == ("Luis", "Lluis", "Notes")
        assert h.journal == [("Notes", [("Luis", "Lluis")], "detected")]
        assert h.saves == 0, "nothing may be written before the countdown ends"


def test_only_the_first_rule_of_an_edit_is_surfaced():
    with _harness() as h:
        h.app._on_autolearn_rules([["maria", "María"], ["lopez", "López"]], "Notes")
        assert h.app._pill.shown == [("maria", "María")]


def test_an_empty_rule_list_offers_nothing():
    with _harness() as h:
        h.app._on_autolearn_rules([], "Notes")
        assert h.app._pill.shown == []
        assert h.app._pending_rule is None
        assert h.journal == []


# --- expiry = save ---------------------------------------------------------

def test_expiry_saves_the_rule_and_routes_a_respell_to_the_context_words():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Notes")
        h.app._on_learn_expired()
        assert h.app._config.learned_replacements == [["Luis", "Lluis"]]
        assert h.app._config.context_words == ["Lluis"]
        assert h.saves == 1
        assert _decisions(h) == ["detected", "saved"]
        assert h.app._pending_rule is None


def test_expiry_of_a_formatting_fix_adds_no_context_word():
    with _harness() as h:
        h.app._on_autolearn_rules([["jose", "José"]], "Slack")
        h.app._on_learn_expired()
        assert h.app._config.learned_replacements == [["jose", "José"]]
        assert h.app._config.context_words == []


def test_a_saved_rule_reaches_the_next_transcription():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Notes")
        h.app._on_learn_expired()
        assert h.app._config.apply_replacements("hola Luis") == "hola Lluis"


def test_expiry_with_nothing_pending_writes_nothing():
    # The pill can only emit once per countdown, but a stray expiry must not
    # re-save whatever was learned last.
    with _harness() as h:
        h.app._on_learn_expired()
        assert h.saves == 0
        assert h.journal == []


# --- cancel ----------------------------------------------------------------

def test_cancel_journals_and_saves_nothing():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Notes")
        h.app._on_learn_cancelled()
        assert h.app._config.learned_replacements == []
        assert h.saves == 0
        assert _decisions(h) == ["detected", "cancelled"]


def test_a_cancelled_rule_cannot_then_expire_into_the_config():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Notes")
        h.app._on_learn_cancelled()
        h.app._on_learn_expired()
        assert h.app._config.learned_replacements == []
        assert h.saves == 0


# --- discard (a new dictation) ---------------------------------------------

def test_discard_interrupts_the_pill_and_journals_the_withdrawal():
    with _harness() as h:
        h.app._on_autolearn_rules([["Luis", "Lluis"]], "Chrome")
        h.app._discard_pending_rule()
        assert h.app._pill.interrupted == 1
        assert h.app._config.learned_replacements == []
        assert h.saves == 0
        assert _decisions(h) == ["detected", "discarded"]


def test_discard_with_nothing_pending_still_clears_the_pill_but_journals_nothing():
    with _harness() as h:
        h.app._discard_pending_rule()
        assert h.app._pill.interrupted == 1
        assert h.journal == []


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
