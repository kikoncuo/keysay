"""Tests for the Accessibility-trust check on the paste path.

The bug being covered: macOS drops a synthetic Cmd+V posted by a process that
is not trusted for Accessibility. CGEventPost has no return value and the
window server logs nothing, so paste_text reported "pasted" for a whole session
while every dictation only ever reached the clipboard — the user's report was
"no insertions anywhere, text always ends up on my clipboard" and the debug log
said the paste had succeeded every time.

So the contract under test is honesty, not insertion: with trust false,
paste_text must return "no_permission" in EVERY config branch, must still leave
the text on the clipboard (the one channel that needs no permission), and must
not schedule anything that would later wipe it.

The real TCC API is never called — _ax_is_process_trusted is injected, which is
also the only way to exercise the true→false transition that this whole check
exists to detect.

Run: QT_QPA_PLATFORM=offscreen python3 tests/test_paste_permission.py
"""

import builtins
import contextlib
import logging
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QObject
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import QApplication

import keysay.history as history
from keysay.app import KeysayApp
from keysay.config import Config
from keysay.paste import paster

_app = QApplication.instance() or QApplication([])

# _on_paste_denied logs the fix at ERROR. Without a handler, logging's
# last-resort writer dumps it into the middle of the PASS/FAIL output.
logging.getLogger("keysay").addHandler(logging.NullHandler())

TEXT = "tell Luis about the meeting"
OTHER = "something the user copied earlier"

# Grabbed before any test swaps it out, so the tests that exercise the real
# reader's failure handling cannot pick up a fake left behind by another one.
_REAL_TRUST_READER = paster._ax_is_process_trusted


# --- harness ---------------------------------------------------------------


class Fakes:
    """Everything paste_text does to the world outside this process."""

    def __init__(self):
        self.clipboard = OTHER
        self.cmd_v = 0
        self.restores = []
        self.ax_attempts = 0
        self.captures = []
        self.trust_lookups = 0


_PATCHED = (
    "_copy_to_clipboard", "_get_clipboard", "_simulate_cmd_v",
    "_restore_clipboard_later", "_insert_via_accessibility", "_record_capture",
    "_activate_app", "_dbg", "_ax_is_process_trusted", "_trust_cache",
    "_last_capture",
)


@contextlib.contextmanager
def _paster(trusted=True, ax_insert_ok=True):
    """Run paster with a fake clipboard, fake Cmd+V and injected trust."""
    f = Fakes()
    saved = {name: getattr(paster, name) for name in _PATCHED}

    def _trust():
        f.trust_lookups += 1
        return trusted

    def _record(text, target_app):
        f.captures.append(text)
        paster._last_capture = ("capture", text)  # shape irrelevant, presence is not

    def _insert(text, target_app=None):
        f.ax_attempts += 1
        return ax_insert_ok

    paster._copy_to_clipboard = lambda text: setattr(f, "clipboard", text)
    paster._get_clipboard = lambda: f.clipboard
    paster._simulate_cmd_v = lambda: setattr(f, "cmd_v", f.cmd_v + 1)
    paster._restore_clipboard_later = lambda s, delay=1.5: f.restores.append(s)
    paster._insert_via_accessibility = _insert
    paster._record_capture = _record
    paster._activate_app = lambda app: None
    paster._dbg = lambda msg: None  # never write to the user's real debug.log
    paster._ax_is_process_trusted = _trust
    paster._trust_cache = None
    paster._last_capture = None
    try:
        yield f
    finally:
        for name, value in saved.items():
            setattr(paster, name, value)


@contextlib.contextmanager
def _trust_source(answers, ttl=None):
    """Inject a sequence of trust answers; each lookup consumes the next one."""
    saved_fn = paster._ax_is_process_trusted
    saved_cache = paster._trust_cache
    saved_ttl = paster._TRUST_TTL_S
    seq = list(answers)
    calls = []

    def _next():
        calls.append(True)
        return seq[min(len(calls) - 1, len(seq) - 1)]

    paster._ax_is_process_trusted = _next
    paster._trust_cache = None
    if ttl is not None:
        paster._TRUST_TTL_S = ttl
    try:
        yield calls
    finally:
        paster._ax_is_process_trusted = saved_fn
        paster._trust_cache = saved_cache
        paster._TRUST_TTL_S = saved_ttl


# --- the trust cache -------------------------------------------------------


def test_repeated_checks_hit_the_cache():
    # Called once per paste, and the TCC lookup is not free.
    with _trust_source([True]) as calls:
        assert all(paster.ax_trusted() for _ in range(5))
        assert len(calls) == 1, f"cache did not hold: {len(calls)} lookups"


def test_cache_expires_so_true_becomes_false_within_a_session():
    # The exact failure being detected: the bundle is replaced under a running
    # process, its grant is invalidated, and the app must notice without a
    # restart.
    import time

    with _trust_source([True, False], ttl=0.05) as calls:
        assert paster.ax_trusted() is True
        time.sleep(0.06)
        assert paster.ax_trusted() is False, "trust never went stale"
        assert len(calls) == 2


def test_force_bypasses_the_cache():
    # The permissions dialog polls once a second waiting for a grant; a cached
    # answer would tell the user it had not worked.
    with _trust_source([False, True]) as calls:
        assert paster.ax_trusted() is False
        assert paster.ax_trusted(force=True) is True
        assert len(calls) == 2


def test_ttl_is_short_enough_to_notice_a_change():
    assert paster._TRUST_TTL_S <= 2.0, "a long cache hides the failure it detects"


def test_unreachable_ax_api_reports_trusted():
    # A pyobjc build exposing AXIsProcessTrusted from neither module must not
    # be read as "denied" — that would refuse to paste on no evidence at all.
    with _no_ax_api():
        assert paster._ax_is_process_trusted() is True


def test_a_broken_ax_api_reports_trusted_instead_of_raising():
    # Not only ImportError. The trust read happens inside _on_transcription_done,
    # a queued pyqtSlot with no try/except, and an exception escaping a queued
    # slot aborts the process (SIGABRT) instead of degrading the paste — so a
    # pyobjc build that raises anything at all must cost us the answer, not the
    # app.
    with _no_ax_api(RuntimeError):
        assert paster._ax_is_process_trusted() is True


def test_a_raising_ax_call_reports_trusted_instead_of_raising():
    # The import can succeed and the call still blow up (objc bridge error, a
    # changed signature). Same rule: fail open, never propagate.
    with _raising_ax_call():
        assert paster._ax_is_process_trusted() is True


def test_paste_survives_an_ax_api_that_raises():
    # End to end, because the crash this guards against was measured in
    # paste_text: a raise from the trust reader propagated straight out of it.
    with _paster(trusted=True) as f:
        paster._ax_is_process_trusted = _REAL_TRUST_READER
        paster._trust_cache = None
        with _no_ax_api(RuntimeError):
            status = paster.paste_text(TEXT, clipboard_fallback=True,
                                       preserve_clipboard=False)
    assert status == "pasted", status
    assert f.cmd_v == 1


@contextlib.contextmanager
def _no_ax_api(exc_type=ImportError):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("ApplicationServices", "Quartz"):
            raise exc_type(f"{name} unavailable in this test")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        yield
    finally:
        builtins.__import__ = real_import


@contextlib.contextmanager
def _raising_ax_call():
    """Both modules import fine; AXIsProcessTrusted() itself explodes."""
    import types

    def _boom():
        raise TypeError("AXIsProcessTrusted signature changed under us")

    saved = {}
    for name in ("ApplicationServices", "Quartz"):
        saved[name] = sys.modules.get(name)
        stub = types.ModuleType(name)
        stub.AXIsProcessTrusted = _boom
        sys.modules[name] = stub
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


# --- paste_text with trust denied ------------------------------------------


def test_clipboard_branch_reports_no_permission():
    # The user's actual config: preserve_clipboard off, clipboard_fallback on.
    with _paster(trusted=False) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=False)
    assert status == "no_permission", status


def test_clipboard_branch_still_posts_the_keystroke_without_trust():
    # Honest status, but do not skip the attempt: a post from an untrusted
    # process is a silent no-op, so it costs nothing, while skipping it turns a
    # paste that would have worked into a manual Cmd+V the moment
    # AXIsProcessTrusted() disagrees with what the window server honours.
    with _paster(trusted=False) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=False)
    assert status == "no_permission", status
    assert f.cmd_v == 1, "gave up on a keystroke that was free to attempt"


def test_preserve_branch_reports_no_permission():
    with _paster(trusted=False) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=True)
    assert status == "no_permission", status
    assert f.ax_attempts == 0, "AX write into another process needs the same trust"
    # The one config where attempting is NOT free: it would clobber the
    # clipboard and schedule a restore that wipes the dictation 1.5 s later.
    assert f.cmd_v == 0


def test_preserve_branch_without_fallback_reports_no_permission():
    # This branch used to answer "clipboard", which makes the caller say
    # "Fn+V to paste" — and Fn+V pastes through the same dropped keystroke.
    with _paster(trusted=False):
        status = paster.paste_text(TEXT, clipboard_fallback=False,
                                   preserve_clipboard=True)
    assert status == "no_permission", status


def test_no_config_combination_claims_pasted_without_trust():
    for preserve in (False, True):
        for fallback in (False, True):
            with _paster(trusted=False):
                status = paster.paste_text(TEXT, clipboard_fallback=fallback,
                                           preserve_clipboard=preserve)
            assert status == "no_permission", (
                f"preserve={preserve} fallback={fallback} -> {status}")


def test_text_reaches_the_clipboard_in_both_branches():
    # The clipboard needs no permission, so it is the one place the dictation
    # survives. Losing it would cost the user the recording.
    for preserve in (False, True):
        with _paster(trusted=False) as f:
            paster.paste_text(TEXT, clipboard_fallback=True,
                              preserve_clipboard=preserve)
        assert f.clipboard == TEXT, f"preserve={preserve}: {f.clipboard!r}"


def test_nothing_restores_the_clipboard_over_the_denied_paste():
    # A restore 1.5 s later would erase the only copy of the dictation
    # precisely when the user has been told to press Cmd+V.
    with _paster(trusted=False) as f:
        paster.paste_text(TEXT, clipboard_fallback=True, preserve_clipboard=True)
    assert f.restores == [], f"scheduled a restore: {f.restores}"


def test_denied_paste_leaves_nothing_for_auto_learn_to_watch():
    # Auto-learn re-reads where the text landed. Nothing landed.
    with _paster(trusted=False):
        paster.paste_text(TEXT, clipboard_fallback=True, preserve_clipboard=False)
        assert paster.get_last_capture() is None


def test_empty_text_is_still_failed_not_no_permission():
    with _paster(trusted=False):
        assert paster.paste_text("", clipboard_fallback=True) == "failed"


# --- paste_text with trust granted (unchanged behaviour) -------------------


def test_clipboard_branch_still_pastes_when_trusted():
    with _paster(trusted=True) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=False)
    assert status == "pasted", status
    assert f.cmd_v == 1
    assert f.clipboard == TEXT
    assert f.captures == [TEXT], "auto-learn capture was skipped"


def test_preserve_branch_still_inserts_via_ax_when_trusted():
    with _paster(trusted=True, ax_insert_ok=True) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=True)
    assert status == "pasted", status
    assert f.ax_attempts == 1
    assert f.cmd_v == 0
    assert f.clipboard == OTHER, "preserve mode touched the clipboard"


def test_preserve_branch_still_falls_back_to_cmd_v_when_ax_fails():
    with _paster(trusted=True, ax_insert_ok=False) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=True,
                                   preserve_clipboard=True)
    assert status == "pasted", status
    assert f.cmd_v == 1
    assert f.restores == [OTHER], "the old clipboard was not restored"


def test_preserve_branch_without_fallback_still_returns_clipboard():
    with _paster(trusted=True, ax_insert_ok=False) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=False,
                                   preserve_clipboard=True)
    assert status == "clipboard", status
    assert f.cmd_v == 0


def test_clipboard_branch_without_fallback_still_returns_clipboard():
    with _paster(trusted=True) as f:
        status = paster.paste_text(TEXT, clipboard_fallback=False,
                                   preserve_clipboard=False)
    assert status == "clipboard", status
    assert f.clipboard == TEXT


# --- Fn+V buffer paste -----------------------------------------------------


def test_buffer_paste_reports_no_permission_and_keeps_the_text():
    with _paster(trusted=False) as f:
        status = paster.paste_from_buffer(TEXT)
    assert status == "no_permission", status
    assert f.cmd_v == 0
    assert f.clipboard == TEXT
    assert f.restores == [], "restore would wipe the text the user must paste"


def test_buffer_paste_unchanged_when_trusted():
    with _paster(trusted=True) as f:
        status = paster.paste_from_buffer(TEXT)
    assert status == "pasted", status
    assert f.cmd_v == 1
    assert f.clipboard == TEXT


# --- app.py surfacing ------------------------------------------------------


class FakePill:
    """Records what app.py asked the pill to do."""

    def __init__(self):
        self.notifications = []
        self.states = []

    def show_notification(self, text, duration_ms=2000):
        self.notifications.append(text)

    def set_state(self, state):
        self.states.append(state)

    def interrupt_learned(self):
        pass


class FakeQTimer:
    """Counts singleShot schedules instead of running them."""

    scheduled = []

    @staticmethod
    def singleShot(ms, fn):  # noqa: N802 — mirrors Qt's spelling
        FakeQTimer.scheduled.append(fn)


@contextlib.contextmanager
def _app_harness():
    """A KeysayApp with only the attributes the paste-denied path reads.

    Built with __new__ like tests/test_autolearn_app_wiring.py: the real
    __init__ opens a QApplication, a hotkey tap and three model loaders, none
    of which this logic touches.
    """
    import keysay.app as app_mod

    app = KeysayApp.__new__(KeysayApp)
    QObject.__init__(app)  # the slot emits _sig_history_updated
    app._config = Config()
    app._config.dynamic_loading = False
    app._pill = FakePill()
    app._paste_denied_shown = False
    app._transcribing = True
    app._last_duration = 1.0
    app._last_raw_text = ""
    app._last_transcription = ""
    app._target_app = None
    app._dbg = lambda msg: None  # never write to the user's real debug.log

    saved_timer = app_mod.QTimer
    saved_add_entry = history.add_entry
    saved_paste_text = paster.paste_text
    saved_buffer = paster.paste_from_buffer
    saved_capture = paster._last_capture
    FakeQTimer.scheduled = []
    app_mod.QTimer = FakeQTimer
    history.add_entry = lambda **kwargs: None  # never touch the real history
    paster._last_capture = None
    try:
        yield app
    finally:
        app_mod.QTimer = saved_timer
        history.add_entry = saved_add_entry
        paster.paste_text = saved_paste_text
        paster.paste_from_buffer = saved_buffer
        paster._last_capture = saved_capture


def test_transcription_done_surfaces_a_denied_paste():
    with _app_harness() as app:
        paster.paste_text = lambda *a, **kw: "no_permission"
        app._on_transcription_done(TEXT)
        assert app._pill.notifications == ["Use Cmd+V"], app._pill.notifications
        assert "idle" not in app._pill.states, "showed the success state"


def test_transcription_done_still_reports_a_real_paste():
    with _app_harness() as app:
        paster.paste_text = lambda *a, **kw: "pasted"
        app._on_transcription_done(TEXT)
        assert app._pill.notifications == []
        assert app._pill.states == ["idle"], app._pill.states


def test_only_one_dialog_however_many_pastes_are_denied():
    with _app_harness() as app:
        for _ in range(4):
            app._on_paste_denied()
        assert len(FakeQTimer.scheduled) == 1, "a dialog per dictation"
        # Each failure still says so on the pill — only the dialog is throttled.
        assert app._pill.notifications == ["Use Cmd+V"] * 4


def test_denied_dialog_is_the_shared_permissions_dialog():
    # Not a second, competing dialog: the existing one already carries the
    # remove-with-minus / re-add-with-plus hint that this failure needs.
    import inspect

    src = inspect.getsource(KeysayApp._show_accessibility_dialog)
    assert "PermissionsDialog" in src


def test_fn_v_reports_denied_instead_of_claiming_a_paste():
    with _app_harness() as app:
        pasted = []
        paster.paste_from_buffer = lambda text, target_app=None: pasted.append(text)
        app._last_transcription = TEXT
        with _trust_source([False]):
            app._handle_fn_v()
        # The thread is fire-and-forget; what matters is the caption.
        assert app._pill.notifications == ["Use Cmd+V"], app._pill.notifications


def test_fn_v_still_says_pasted_when_trusted():
    with _app_harness() as app:
        paster.paste_from_buffer = lambda text, target_app=None: None
        app._last_transcription = TEXT
        with _trust_source([True]):
            app._handle_fn_v()
        assert app._pill.notifications == ["Pasted"], app._pill.notifications


def test_denied_caption_fits_the_pill():
    # The notify capsule is 100 px wide and _paint_notify draws into it with
    # 8 px of padding a side; QPainter clips, so a longer caption is silently
    # cut mid-word (the same trap short_line() documents in startup_progress).
    from keysay.ui.pill import _NOTIFY_SIZE
    from keysay.ui.theme import sans

    caption = "Use Cmd+V"
    usable = _NOTIFY_SIZE.width() - 16
    assert QFontMetrics(sans(11)).horizontalAdvance(caption) <= usable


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
