"""Tests for the auto-learn watcher and journal.

The reader is injected everywhere, so none of this touches the Accessibility
API, the screen, or the user's real journal file. Ceilings and poll intervals
are shortened by two orders of magnitude — the logic under test is the state
machine, not the wall clock.

Run: python3 tests/test_autolearn_watcher.py
"""

import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.autolearn.journal import append_decision, read_journal
from keysay.autolearn.watcher import EditWatcher, rules_from_pasted

# Fast enough that the whole suite runs in well under a second, slow enough
# that the poll loop really iterates.
POLL = 0.01
CEILING = 0.4


class FakeReader:
    """Returns scripted window contents, one per poll; then repeats the last.

    Records how many times it was called so a test can assert the watcher
    actually stopped rather than merely stopped firing.
    """

    def __init__(self, sequence):
        self._sequence = list(sequence)
        self.calls = 0

    def __call__(self):
        value = self._sequence[min(self.calls, len(self._sequence) - 1)]
        self.calls += 1
        return value


class Collector:
    def __init__(self):
        self.calls = []

    def __call__(self, rules):
        self.calls.append(rules)


def _run(watcher, timeout=5.0):
    watcher.start()
    watcher.join(timeout)
    assert not watcher.is_alive(), "watcher thread did not stop"


# --- detection -------------------------------------------------------------

def test_edit_fires_callback_once_with_the_rule():
    pasted = "tell Luis about it"
    reader = FakeReader([pasted, pasted, "tell Lluis about it"])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == [[("Luis", "Lluis")]], got.calls


def test_accent_fix_is_learned():
    pasted = "manana veo a jose"
    reader = FakeReader([pasted, "manana veo a José"])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == [[("jose", "José")]], got.calls


def test_callback_fires_exactly_once_even_if_edits_continue():
    pasted = "tell Luis about it"
    reader = FakeReader(
        [pasted, "tell Lluis about it", "tell Lluis about it now"]
    )
    got = Collector()
    watcher = EditWatcher(pasted, reader, got, POLL, CEILING)
    _run(watcher)
    assert len(got.calls) == 1
    assert watcher.fired


def test_surrounding_context_is_ignored_and_still_aligns():
    # The window carries the user's own text on both sides of our paste; the
    # rule must still come out of the middle.
    pasted = "tell Luis about it"
    before = "Notes from the meeting. " + pasted + " Then we left."
    after = "Notes from the meeting. tell Lluis about it Then we left."
    reader = FakeReader([before, after])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == [[("Luis", "Lluis")]], got.calls


# --- non-detection ---------------------------------------------------------

def test_no_change_never_fires():
    pasted = "tell Luis about it"
    reader = FakeReader([pasted])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == []
    assert reader.calls > 2, "should have polled repeatedly until the ceiling"


def test_unlearnable_change_keeps_watching_then_stops_at_ceiling():
    pasted = "tell Luis about it"
    # A whole new sentence typed after ours: insertion only, nothing to learn.
    reader = FakeReader([pasted, pasted + " I will call later.",
                         pasted + " I will call later today."])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == []


def test_edit_outside_the_pasted_text_is_not_learned():
    # The user fixes a word in THEIR text inside our read window. We have no
    # claim that the ASR got it wrong, so no rule.
    pasted = "tell Luis about it"
    before = "meeting with Marta. " + pasted
    after = "meeting with Martha. " + pasted
    reader = FakeReader([before, after])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == []


def test_rewrite_is_not_learned():
    pasted = "tell Luis about it"
    reader = FakeReader([pasted, "forget it, I will handle this myself"])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == []


# --- stopping conditions ---------------------------------------------------

def test_cancel_stops_the_watcher_before_it_can_fire():
    pasted = "tell Luis about it"
    started = threading.Event()

    class SlowReader:
        calls = 0

        def __call__(self):
            SlowReader.calls += 1
            started.set()
            return pasted

    got = Collector()
    watcher = EditWatcher(pasted, SlowReader(), got, 0.05, 30.0)
    watcher.start()
    assert started.wait(5.0), "watcher never polled"
    watcher.cancel()
    watcher.join(5.0)
    assert not watcher.is_alive(), "cancel did not stop the thread"
    assert got.calls == []


def test_cancel_before_start_is_harmless():
    got = Collector()
    watcher = EditWatcher("tell Luis about it", FakeReader(["x"]), got, POLL, 30.0)
    watcher.cancel()
    watcher.cancel()  # twice, from any thread, always safe
    _run(watcher)
    assert got.calls == []


def test_element_death_stops_the_watcher():
    pasted = "tell Luis about it"
    # None = the field (or its app) is gone. Anything "after" it must never be
    # read, so the edit in the third slot is not learned.
    reader = FakeReader([pasted, None, "tell Lluis about it"])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, 30.0))
    assert got.calls == []
    assert reader.calls == 2, f"kept reading a dead element ({reader.calls})"


def test_dead_on_the_first_read_stops_immediately():
    got = Collector()
    reader = FakeReader([None])
    _run(EditWatcher("tell Luis about it", reader, got, POLL, 30.0))
    assert reader.calls == 1
    assert got.calls == []


# --- the paste that has not landed yet -------------------------------------

def test_an_empty_read_waits_instead_of_ending_the_watch():
    """"" is "readable, but our paste is not there yet" — keep polling.

    MEASURED: a Chromium Cmd+V is applied ~0.6 s after the keystroke and the
    first poll is at 1.0 s, so a cold Slack composer can still be empty on poll
    1. Ending there (which is what an empty read used to do) means auto-learn
    can never fire in Slack at all.
    """
    pasted = "tell Luis about it"
    reader = FakeReader(["", "", pasted, "tell Lluis about it"])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == [[("Luis", "Lluis")]], got.calls


def test_an_empty_read_never_becomes_the_baseline():
    """The reason "" cannot simply be compared like any other window.

    With "" as the baseline, our own paste reads as an insertion on the next
    poll, and every real edit afterwards is derived against the wrong starting
    text — no rule could ever come out.
    """
    pasted = "tell Luis about it"
    reader = FakeReader(["", pasted])
    got = Collector()
    _run(EditWatcher(pasted, reader, got, POLL, CEILING))
    assert got.calls == [], "an arriving paste is not an edit"


def test_ceiling_stops_the_watcher():
    pasted = "tell Luis about it"
    reader = FakeReader([pasted])
    got = Collector()
    t0 = time.monotonic()
    _run(EditWatcher(pasted, reader, got, POLL, 0.2), timeout=3.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"ceiling not honoured ({elapsed:.2f}s)"


def test_callback_exception_does_not_leak_out_of_the_thread():
    pasted = "tell Luis about it"

    def boom(rules):
        raise RuntimeError("slot blew up")

    _run(EditWatcher(pasted, FakeReader([pasted, "tell Lluis about it"]),
                     boom, POLL, CEILING))


# --- rule filtering --------------------------------------------------------

def test_rules_from_pasted_keeps_only_our_words():
    rules = [("Luis", "Lluis"), ("Marta", "Martha")]
    assert rules_from_pasted(rules, "tell Luis about it") == [("Luis", "Lluis")]


def test_rules_from_pasted_matches_case_and_accent_insensitively():
    # The find-side comes from the window, which may differ in case from what
    # we pasted after the target app autocapitalised it.
    assert rules_from_pasted([("jose", "José")], "hola Jose") == [("jose", "José")]


# --- journal ---------------------------------------------------------------

def test_journal_appends_one_line_per_decision():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "autolearn.jsonl")
        append_decision("Slack", [("Luis", "Lluis")], "detected", path)
        append_decision("Notes", [("jose", "José")], "detected", path)
        entries = read_journal(path)
        assert len(entries) == 2
        assert entries[0]["app"] == "Slack"
        assert entries[0]["rules"] == [["Luis", "Lluis"]]
        assert entries[0]["decision"] == "detected"
        assert entries[1]["rules"] == [["jose", "José"]]


def test_journal_line_holds_nothing_but_the_agreed_four_fields():
    """The privacy contract: app name, rule pairs, decision, timestamp."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "autolearn.jsonl")
        append_decision("Notes", [("Luis", "Lluis")], "detected", path)
        with open(path) as f:
            line = json.loads(f.read().strip())
        assert set(line) == {"ts", "app", "rules", "decision"}, set(line)


def test_journal_never_raises_on_an_unwritable_path():
    # Journalling is diagnostics; it may not take the app down with it.
    append_decision("Notes", [("Luis", "Lluis")], "detected", "/nope/nope.jsonl")


def test_read_journal_skips_corrupt_lines():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "autolearn.jsonl")
        append_decision("Notes", [("Luis", "Lluis")], "detected", path)
        with open(path, "a") as f:
            f.write("{ not json\n\n")
        append_decision("Notes", [("jose", "José")], "detected", path)
        assert len(read_journal(path)) == 2


def test_read_journal_of_a_missing_file_is_empty():
    with tempfile.TemporaryDirectory() as d:
        assert read_journal(os.path.join(d, "nothing.jsonl")) == []


# --- threading contract ----------------------------------------------------

def test_autolearn_package_does_not_import_pyqt6():
    """The watcher runs off the Qt main thread; importing Qt there segfaulted
    the app once. Guard it in the one place that would notice."""
    import keysay.autolearn.journal  # noqa: F401
    import keysay.autolearn.learner  # noqa: F401
    import keysay.autolearn.watcher  # noqa: F401

    assert "PyQt6" not in sys.modules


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
