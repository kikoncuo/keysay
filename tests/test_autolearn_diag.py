"""Tests for auto-learn's diagnostics, and for the capture gate they exposed.

Two things are under test here, and they arrived together:

  1. The diagnostic channel. keysay/autolearn/* reported through logger.debug,
     which the packaged .app discards (no --verbose, so __main__ installs no
     FileHandler). Everything the watcher knew was thrown away, which is why a
     feature that never fired left nothing to read. diag.set_sink is the seam
     app.py wires to the writer that does reach debug.log.

  2. ax.is_google_docs, which the diagnostics were built to inspect and which
     turned out to be wrong. MEASURED on this machine: Slack's empty message
     composer answers AXNumberOfCharacters with 1, and an empty Chromium
     contenteditable with 0. The old char-count signature therefore filed every
     Electron target whose paste had not been applied yet as the Google Docs
     canvas, and dropped it silently and for good.

No Accessibility API is touched: ax._get is replaced by a fake for the duration
of each test, so the gates run against scripted attribute values.

Run: python3 tests/test_autolearn_diag.py
"""

import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.autolearn import ax, diag
from keysay.autolearn.learner import derive_rules, derive_rules_explained
from keysay.autolearn.watcher import EditWatcher

AX_OK = 0
AX_NO_VALUE = -25212


# --- fakes -----------------------------------------------------------------


class FakeElement:
    """An AX element as a dict of attribute -> value. Missing = no value."""

    def __init__(self, **attrs):
        self.attrs = attrs


@contextlib.contextmanager
def _fake_ax():
    """Route ax._get at FakeElement instead of the Accessibility API."""
    real_get = ax._get

    def fake_get(element, attribute):
        if isinstance(element, FakeElement) and attribute in element.attrs:
            return AX_OK, element.attrs[attribute]
        if isinstance(element, FakeElement):
            return AX_NO_VALUE, None
        return real_get(element, attribute)

    ax._get = fake_get
    try:
        yield
    finally:
        ax._get = real_get


@contextlib.contextmanager
def _fake_window(sequence):
    """Script what ax.read_window returns, one value per call.

    make_reader's other read (element_alive) goes through ax._get and is
    covered by _fake_ax; AXStringForRange is not, because it needs the real
    parameterised-attribute API.
    """
    real = ax.read_window
    calls = [0]

    def fake(_capture):
        value = sequence[min(calls[0], len(sequence) - 1)]
        calls[0] += 1
        return value

    ax.read_window = fake
    try:
        yield
    finally:
        ax.read_window = real


def _capture(element):
    return ax.AXCapture(
        element=element, caret_range=(20, 0), pasted_text="tell Luis about it",
        bundle_id="com.tinyspeck.slackmacgap", app_name="Slack",
    )


@contextlib.contextmanager
def _sink():
    """Collect diagnostic lines instead of writing them anywhere."""
    lines = []
    previous = diag.get_sink()
    diag.set_sink(lines.append)
    try:
        yield lines
    finally:
        diag.set_sink(previous)


class FakeReader:
    def __init__(self, sequence):
        self._sequence = list(sequence)
        self.calls = 0

    def __call__(self):
        value = self._sequence[min(self.calls, len(self._sequence) - 1)]
        self.calls += 1
        return value


POLL = 0.01
CEILING = 0.3


def _joined(lines):
    return "\n".join(lines)


# --- the sink --------------------------------------------------------------


def test_no_sink_means_diagnostics_are_dropped_not_raised():
    diag.set_sink(None)
    diag.dbg("nobody is listening")  # must not raise


def test_a_wired_sink_receives_the_line_tagged_as_autolearn():
    with _sink() as lines:
        diag.dbg("hello")
    assert lines == ["[autolearn] hello"]


def test_a_sink_that_raises_cannot_take_the_app_down():
    def broken(_line):
        raise IOError("disk full")

    previous = diag.get_sink()
    diag.set_sink(broken)
    try:
        diag.dbg("still fine")
    finally:
        diag.set_sink(previous)


def test_app_py_wires_the_sink_to_its_own_debug_writer():
    """The whole point: the packaged app must not need --verbose to see this."""
    from keysay.app import KeysayApp

    app = KeysayApp.__new__(KeysayApp)
    written = []
    app._dbg = written.append
    try:
        app._wire_autolearn_diagnostics()
        diag.dbg("from the watcher thread")
        assert written[-1] == "[autolearn] from the watcher thread", written
    finally:
        diag.set_sink(None)


def test_the_wiring_says_so_in_the_log_either_way():
    """A log with no [autolearn] line at all must not be ambiguous.

    "the sink was never wired" and "the watcher never said anything" are
    different diagnoses, and the failure branch used to report through
    logger.debug — the one channel the packaged app is known to discard.
    """
    from keysay.app import KeysayApp

    app = KeysayApp.__new__(KeysayApp)
    written = []
    app._dbg = written.append
    try:
        app._wire_autolearn_diagnostics()
        assert any("wired" in line for line in written), written
    finally:
        diag.set_sink(None)

    broken = KeysayApp.__new__(KeysayApp)
    failed = []

    def dbg(line):
        # The sink is set from inside the try, so raising here is how the
        # failure branch is reached without breaking the import.
        failed.append(line)
        raise RuntimeError("nowhere to write")

    broken._dbg = dbg
    try:
        broken._wire_autolearn_diagnostics()
    except Exception as exc:  # must not escape
        raise AssertionError(f"wiring raised: {exc}")
    finally:
        diag.set_sink(None)


# --- what the watcher reports ----------------------------------------------


def test_a_watch_that_learns_nothing_still_reports_every_poll_and_its_ending():
    pasted = "tell Luis about it"
    with _sink() as lines:
        w = EditWatcher(pasted, FakeReader([pasted]), lambda r: None, POLL, CEILING)
        w.start()
        w.join(5.0)
    text = _joined(lines)
    assert "watch start:" in text
    assert "pasted_len=18" in text
    assert "baseline len=18" in text
    assert "changed=False" in text
    assert "reason=ceiling" in text, text


def test_a_rejected_edit_names_the_gate_that_rejected_it():
    # A wholesale rewrite: the aligned runs no longer have equal lengths, so
    # the span-mismatch gate is the one that stops it. Which gate it is matters
    # less than that the log says which — "no rule" alone left six candidates.
    pasted = "tell Luis about it"
    with _sink() as lines:
        w = EditWatcher(
            pasted,
            FakeReader([pasted, "forget it, I will handle this myself"]),
            lambda r: None, POLL, CEILING,
        )
        w.start()
        w.join(5.0)
    text = _joined(lines)
    assert "derive=span-mismatch" in text, text
    assert "rules=0" in text


def test_an_edit_to_the_users_own_text_is_named_not_in_pasted():
    """A rule was derived and then dropped because we never pasted that word.

    Distinct from every learner gate: the derivation succeeded, so blaming one
    of them would send the next reader looking in the wrong file.
    """
    pasted = "tell Luis about it"
    with _sink() as lines:
        w = EditWatcher(
            pasted,
            FakeReader(["meeting with Marta. " + pasted,
                        "meeting with Martha. " + pasted]),
            lambda r: None, POLL, CEILING,
        )
        w.start()
        w.join(5.0)
    assert "derive=not-in-pasted" in _joined(lines)


def test_a_learned_edit_reports_the_fired_ending():
    pasted = "tell Luis about it"
    with _sink() as lines:
        w = EditWatcher(
            pasted, FakeReader([pasted, "tell Lluis about it"]),
            lambda r: None, POLL, CEILING,
        )
        w.start()
        w.join(5.0)
    text = _joined(lines)
    assert "derive=ok rules=1" in text, text
    assert "reason=fired" in text


def test_a_dead_element_is_reported_as_unreadable_not_as_a_ceiling():
    with _sink() as lines:
        w = EditWatcher("tell Luis about it", FakeReader([None]),
                        lambda r: None, POLL, 30.0)
        w.start()
        w.join(5.0)
    text = _joined(lines)
    assert "read=None" in text
    assert "reason=unreadable" in text, text


def test_a_cancelled_watch_says_so():
    import threading

    polled = threading.Event()

    def reader():
        polled.set()
        return "tell Luis about it"

    with _sink() as lines:
        w = EditWatcher("tell Luis about it", reader, lambda r: None, 0.02, 30.0)
        w.start()
        assert polled.wait(5.0)
        w.cancel()
        w.join(5.0)
    assert "reason=cancelled" in _joined(lines)


def test_diagnostics_never_carry_the_window_text():
    """The privacy contract. debug.log is a file the user may paste anywhere."""
    secret = "the eagle lands at midnight in Lisbon"
    with _sink() as lines:
        w = EditWatcher(
            secret, FakeReader([secret, secret.replace("eagle", "beagle")]),
            lambda r: None, POLL, CEILING,
        )
        w.start()
        w.join(5.0)
    text = _joined(lines)
    for word in ("eagle", "midnight", "Lisbon", "beagle"):
        assert word not in text, f"{word!r} leaked into a diagnostic: {text}"


# --- the gate the diagnostics exposed --------------------------------------


def test_slacks_empty_composer_is_not_google_docs():
    """MEASURED: Slack's empty composer answers AXNumberOfCharacters with 1.

    The old signature ("<= 2 characters while we pasted more") called that
    Google Docs, so an Electron target that had not applied our Cmd+V yet was
    dropped for good instead of being retried on the next dictation.
    """
    with _fake_ax():
        composer = FakeElement(AXRole="AXTextArea", AXNumberOfCharacters=1)
        assert not ax.is_google_docs(composer)


def test_an_empty_chromium_contenteditable_is_not_google_docs():
    # MEASURED: an empty contenteditable answers 0, not 1.
    with _fake_ax():
        assert not ax.is_google_docs(
            FakeElement(AXRole="AXTextArea", AXNumberOfCharacters=0)
        )


def test_google_docs_is_still_recognised_by_its_description():
    with _fake_ax():
        docs = FakeElement(
            AXRole="AXTextArea",
            AXDescription="Document content",
            AXNumberOfCharacters=2,
        )
        assert ax.is_google_docs(docs)


def test_an_empty_window_before_any_text_is_read_as_not_yet_not_as_gone():
    """The same asynchrony, one step later than is_google_docs.

    A Chromium Cmd+V is applied ~0.6 s after the keystroke and the watcher's
    first poll is at 1.0 s, so a cold Slack composer can still read empty
    there. Returning None would end the watch at poll 1, for good — which is
    what the char-count Google Docs signature did at capture time, moved into
    the reader.
    """
    with _fake_ax(), _fake_window(["", "", "tell Luis about it"]):
        read = ax.make_reader(_capture(FakeElement(AXRole="AXTextArea")))
        assert read() == ""
        assert read() == ""
        assert read() == "tell Luis about it"


def test_a_window_that_empties_after_our_paste_was_seen_ends_the_watch():
    # The opposite situation, and it needs the opposite answer: the field held
    # our text and no longer does, so the user sent the message or closed the
    # document and no later poll can recover it.
    with _fake_ax(), _fake_window(["tell Luis about it", ""]):
        read = ax.make_reader(_capture(FakeElement(AXRole="AXTextArea")))
        assert read() == "tell Luis about it"
        assert read() is None


def test_the_two_empty_windows_are_told_apart_in_the_log():
    with _fake_ax(), _fake_window(["", "tell Luis about it", ""]), _sink() as lines:
        read = ax.make_reader(_capture(FakeElement(AXRole="AXTextArea")))
        read(), read(), read()
    text = _joined(lines)
    assert "the paste has not landed yet" in text, text
    assert "no longer holds any text" in text, text


def test_a_field_holding_less_than_we_pasted_has_not_got_our_paste_yet():
    with _fake_ax():
        composer = FakeElement(AXNumberOfCharacters=1)
        assert not ax.paste_is_visible(composer, 34)


def test_a_field_holding_our_paste_is_visible():
    with _fake_ax():
        assert ax.paste_is_visible(FakeElement(AXNumberOfCharacters=34), 34)
        assert ax.paste_is_visible(FakeElement(AXNumberOfCharacters=500), 34)


def test_a_field_that_will_not_say_how_long_it_is_is_not_assumed_empty():
    """No count is not evidence of absence — the read then fails or does not."""
    with _fake_ax():
        assert ax.paste_is_visible(FakeElement(), 34)


def test_the_read_window_still_covers_a_paste_that_lands_after_the_capture():
    """Why paste_is_visible reports instead of rejecting.

    A capture taken before Chromium applied the Cmd+V anchors on the PRE-paste
    caret. The window has to still cover the text once it arrives, or refusing
    the capture would be the right call after all.
    """
    for caret_before, pasted_len in ((0, 34), (0, 400), (1000, 34), (37, 120)):
        start, length = ax.window_bounds(caret_before, pasted_len)
        # The paste lands where the caret was, and runs pasted_len characters.
        assert start <= caret_before
        assert start + length >= caret_before + pasted_len, (
            f"window ({start},{length}) misses a {pasted_len}-char paste at "
            f"{caret_before}"
        )


def test_a_secure_field_is_still_never_watched():
    with _fake_ax():
        assert ax.is_secure(FakeElement(AXRole="AXSecureTextField"))
        assert not ax.is_secure(FakeElement(AXRole="AXTextArea"))


# --- gate names --------------------------------------------------------------


def test_every_gate_name_is_reachable_and_derive_rules_agrees_with_it():
    """The explained form is the implementation; derive_rules is the wrapper.

    Asserted together so the two can never drift into disagreeing about whether
    an edit is learnable.
    """
    cases = [
        ("", "anything", "no-words"),
        ("hola Luis", "hola Luis!", "no-word-edit"),
        ("tell Luis about it", "tell Luis and Marta about it now", "rewrite-threshold"),
        ("call Luis today", "call Luis tomorrow", "unrelated-word"),
        ("tell Luis about it", "tell Luis about it now", "insert-delete-only"),
        ("hola Luis", "hola Lluis", "ok"),
    ]
    for pasted, later, expected in cases:
        rules, gate = derive_rules_explained(pasted, later)
        assert gate == expected, f"{pasted!r} -> {later!r}: {gate}"
        assert rules == derive_rules(pasted, later)


def test_a_stopword_only_edit_is_named_unsafe_find():
    # "the" -> "The" clears the alignment gates and is then dropped by the
    # find-side guard; without a name for it the log would say "no rules" and
    # leave the reader to guess which of six gates that was.
    rules, gate = derive_rules_explained(
        "we saw the boat", "we saw The boat"
    )
    assert rules == []
    assert gate == "unsafe-find", gate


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
