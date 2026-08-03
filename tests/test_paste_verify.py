"""Tests for the AX insert read-back verification in keysay/paste/paster.py.

Chromium-family apps (Chrome, Slack, Teams, Dia, WhatsApp) return err == 0 from
AXUIElementSetAttributeValue(AXSelectedText) without inserting anything, which
silently lost dictations whenever preserve_clipboard was on. insertion_verdict()
is the pure decision that turns a read-back into "use it" / "fall back to
Cmd+V", so it can be tested with no AX and no focused window.

Run: python3 tests/test_paste_verify.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.paste import paster
from keysay.paste.paster import insertion_verdict


TEXT = "tell Luis about the meeting"


# --- verified --------------------------------------------------------------

def test_verified_exact_readback():
    assert insertion_verdict(TEXT, TEXT) == "verified"


def test_verified_with_surrounding_document_text():
    readback = "earlier line\n" + TEXT + " and then some more"
    assert insertion_verdict(TEXT, readback) == "verified"


def test_verified_when_window_clips_neighbouring_words():
    # The bounded read starts mid-word on the left and ends mid-word on the
    # right; those partial tokens must not stop the match.
    assert insertion_verdict(TEXT, "ntence " + TEXT + " tomor") == "verified"


def test_verified_despite_smart_quote_substitution():
    # Rich editors rewrite what they are handed. A substring test would call
    # this a failure and paste the text a second time.
    inserted = 'he said "it\'s fine" - really'
    readback = 'he said “it’s fine” — really'
    assert insertion_verdict(inserted, readback) == "verified"


def test_verified_despite_whitespace_normalisation():
    assert insertion_verdict("hola   que\ttal", "hola que tal") == "verified"


def test_verified_despite_autocapitalisation():
    assert insertion_verdict("hola que tal", "Hola que tal") == "verified"


def test_verified_empty_insert_has_nothing_to_find():
    assert insertion_verdict("", "whatever is there") == "verified"


def test_verified_punctuation_only_insert():
    # No word tokens to match on: falls back to a literal search.
    assert insertion_verdict("...", "wait ... ok") == "verified"


# --- missing ---------------------------------------------------------------

def test_missing_when_readback_lacks_the_text():
    assert insertion_verdict(TEXT, "some unrelated text already here") == "missing"


def test_missing_when_field_is_empty():
    assert insertion_verdict(TEXT, "") == "missing"


def test_missing_google_docs_zero_width_spaces():
    # Google Docs' AX tree exposes only zero-width spaces, never real content.
    assert insertion_verdict(TEXT, "​" * 40) == "missing"


def test_missing_when_only_part_of_the_text_landed():
    assert insertion_verdict(TEXT, "tell Luis about") == "missing"


def test_missing_when_words_are_present_but_not_contiguous():
    # A stale document that happens to contain our words scattered around is
    # not evidence that this paste landed.
    assert insertion_verdict(TEXT, "tell me about Luis and the meeting") == "missing"


def test_missing_punctuation_only_insert_absent():
    assert insertion_verdict("...", "no ellipsis here") == "missing"


# --- before/after snapshot -------------------------------------------------

def test_missing_when_nothing_about_the_field_changed():
    # The Chromium lie with the same phrase already at the caret: the words are
    # there, but they are the PREVIOUS paste. Nothing changed -> nothing landed.
    assert insertion_verdict(TEXT, "note: " + TEXT, "note: " + TEXT) == "missing"


def test_verified_when_the_field_changed_and_contains_the_text():
    assert insertion_verdict(TEXT, "note: " + TEXT, "note: ") == "verified"


def test_repeated_dictation_into_the_same_spot_is_verified_when_it_lands():
    # Same phrase twice, this time it really was inserted: the field grew.
    assert insertion_verdict(TEXT, TEXT + " " + TEXT, TEXT + " ") == "verified"


def test_before_snapshot_is_optional():
    assert insertion_verdict(TEXT, "x " + TEXT, None) == "verified"


def test_poll_verify_passes_the_before_snapshot_through():
    calls = {"n": 0}

    def reader():
        calls["n"] += 1
        return "stuck " + TEXT

    verdict = _with_fast_budget(
        lambda: paster._poll_verify(TEXT, reader, "stuck " + TEXT)
    )
    assert verdict == "missing"
    assert calls["n"] > 1, "an unchanged field should still be re-polled"


# --- unknown (AX read failed) ---------------------------------------------

def test_unknown_when_read_back_failed():
    assert insertion_verdict(TEXT, None) == "unknown"


def test_unknown_for_empty_insert_too():
    # None means "we saw nothing", which is different from "we saw an empty
    # field" — never claim verification off a failed read.
    assert insertion_verdict("", None) == "unknown"


# --- polling wrapper -------------------------------------------------------

def _with_fast_budget(fn):
    """Shrink the poll budget so the tests do not sleep for half a second."""
    budget, poll = paster._VERIFY_BUDGET_S, paster._VERIFY_POLL_S
    paster._VERIFY_BUDGET_S, paster._VERIFY_POLL_S = 0.12, 0.02
    try:
        return fn()
    finally:
        paster._VERIFY_BUDGET_S, paster._VERIFY_POLL_S = budget, poll


def test_poll_verify_returns_on_first_read_when_present():
    reads = []

    def reader():
        reads.append(1)
        return TEXT

    assert _with_fast_budget(lambda: paster._poll_verify(TEXT, reader)) == "verified"
    assert len(reads) == 1, "a landed insert must not cost extra reads"


def test_poll_verify_waits_for_an_async_web_view():
    # Chromium applies AX writes asynchronously: the first read can be empty
    # while the insert is still on its way.
    state = {"n": 0}

    def reader():
        state["n"] += 1
        return TEXT if state["n"] >= 3 else ""

    assert _with_fast_budget(lambda: paster._poll_verify(TEXT, reader)) == "verified"
    assert state["n"] == 3


def test_poll_verify_gives_up_and_reports_missing():
    assert _with_fast_budget(lambda: paster._poll_verify(TEXT, lambda: "")) == "missing"


def test_poll_verify_reports_unknown_when_reads_never_work():
    assert _with_fast_budget(lambda: paster._poll_verify(TEXT, lambda: None)) == "unknown"


# --- the broken-app cache --------------------------------------------------

class _FakeApp:
    """Just enough NSRunningApplication for _insert_via_accessibility."""

    def __init__(self, bundle):
        self._bundle = bundle

    def processIdentifier(self):  # noqa: N802
        return 99999

    def localizedName(self):  # noqa: N802
        return "FakeApp"

    def bundleIdentifier(self):  # noqa: N802
        return self._bundle


def test_known_broken_app_is_skipped_without_touching_ax():
    # Once an app has been caught lying, the next paste must not pay the
    # verification budget again — it should bail out before ANY AX call.
    real_import_ax = paster._import_ax

    def tripwire():
        raise AssertionError("AX machinery touched despite known-broken app")

    paster._import_ax = tripwire
    paster._AX_INSERT_BROKEN.add("com.test.liar")
    try:
        assert paster._insert_via_accessibility(
            "hola", target_app=_FakeApp("com.test.liar")) is False
    finally:
        paster._import_ax = real_import_ax
        paster._AX_INSERT_BROKEN.discard("com.test.liar")


def test_unknown_app_still_attempts_ax():
    # The cache must only short-circuit apps that actually earned it. For
    # everyone else the AX path runs — here _import_ax raising proves it was
    # reached, and the function's blanket except turns that into False.
    real_import_ax = paster._import_ax
    reached = []

    def tracer():
        reached.append(True)
        raise RuntimeError("stop here — reaching AX is the point")

    paster._import_ax = tracer
    try:
        assert paster._insert_via_accessibility(
            "hola", target_app=_FakeApp("com.test.honest")) is False
        assert reached, "AX path was never attempted for an unknown app"
    finally:
        paster._import_ax = real_import_ax
        paster._AX_INSERT_BROKEN.discard("com.test.honest")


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
