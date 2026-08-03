"""Tests for the pill's auto-learn countdown state.

Runs under the offscreen QPA — set here rather than left to the caller,
because the pill's _apply_macos_window_flags reaches through winId() into
AppKit, and on any non-cocoa platform that pointer is not an NSView (the pill
guards for exactly this; without the guard `set_state` SEGFAULTS offscreen).

Events are delivered two ways on purpose: QTest for the click, which proves the
real Qt event path reaches the handler, and hand-built QMouseEvents for the
drag, because QTest.mouseMove does not carry the held button that the pill's
drag logic tests.

Run: python3 tests/test_pill_learned.py
"""

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QEnterEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from keysay.ui.pill import FloatingPill

_app = QApplication.instance() or QApplication([])

# Long enough that a countdown under test never expires mid-assertion on a
# loaded machine; the expiry tests inject their own short duration instead.
LONG = 30.0


class Spy:
    """Counts signal emissions (pytest-free, like the rest of tests/)."""

    def __init__(self):
        self.count = 0

    def __call__(self, *args):
        self.count += 1


def _pill(*, learned=True, duration_s=LONG):
    pill = FloatingPill()
    if learned:
        pill.show_learned("Luis", "Lluis", duration_s=duration_s)
    return pill


def _caption(pill) -> str:
    """What the pill would paint right now."""
    return "✕ Cancel" if pill._learned_hover else pill._learned_text


def _press(pill, dx=0, dy=0):
    origin = pill.frameGeometry().topLeft()
    pos = QPointF(5.0, 5.0)
    glob = QPointF(origin.x() + 5 + dx, origin.y() + 5 + dy)
    return pos, glob


def _mouse(kind, pos, glob, buttons):
    return QMouseEvent(
        kind, pos, glob, Qt.MouseButton.LeftButton, buttons,
        Qt.KeyboardModifier.NoModifier,
    )


def _drag(pill, dx, dy):
    """press → move by (dx,dy) → release, straight into the handlers."""
    pos, glob = _press(pill)
    pill.mousePressEvent(
        _mouse(QEvent.Type.MouseButtonPress, pos, glob, Qt.MouseButton.LeftButton)
    )
    moved = QPointF(glob.x() + dx, glob.y() + dy)
    pill.mouseMoveEvent(
        _mouse(QEvent.Type.MouseMove, pos, moved, Qt.MouseButton.LeftButton)
    )
    pill.mouseReleaseEvent(
        _mouse(QEvent.Type.MouseButtonRelease, pos, moved, Qt.MouseButton.NoButton)
    )


def _spin(predicate, timeout_s=5.0):
    """Pump the event loop until predicate() or the timeout. Returns the result."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


# --- entering the state ----------------------------------------------------

def test_show_learned_enters_the_learned_state():
    pill = _pill()
    assert pill._state == "learned"


def test_caption_names_both_sides_of_the_rule():
    pill = _pill()
    assert "Learned" in pill._learned_text
    assert "Luis" in pill._learned_text and "Lluis" in pill._learned_text


def test_long_words_are_truncated_so_the_capsule_stays_pill_sized():
    pill = FloatingPill()
    pill.show_learned("a" * 40, "b" * 40, duration_s=LONG)
    assert "a" * 40 not in pill._learned_text
    assert "…" in pill._learned_text


def test_the_capsule_is_sized_from_its_caption():
    short = FloatingPill()
    short.show_learned("Luis", "Lluis", duration_s=LONG)
    wide = FloatingPill()
    wide.show_learned("Barcelona", "Bartzelona", duration_s=LONG)
    assert wide._learned_size.width() > short._learned_size.width()


def test_the_deadline_is_the_injected_duration_away():
    pill = FloatingPill()
    t0 = time.monotonic()
    pill.show_learned("Luis", "Lluis", duration_s=2.5)
    assert 2.3 < pill._learned_deadline - t0 < 2.7


def test_a_second_rule_restarts_the_countdown():
    pill = _pill(duration_s=LONG)
    first = pill._learned_deadline
    time.sleep(0.02)
    pill.show_learned("jose", "José", duration_s=LONG)
    assert pill._learned_deadline > first
    assert "José" in pill._learned_text


# --- hover -----------------------------------------------------------------

def _enter(pill):
    p = QPointF(5.0, 5.0)
    pill.enterEvent(QEnterEvent(p, p, p))


def test_hover_swaps_the_caption_for_the_action():
    pill = _pill()
    _enter(pill)
    assert pill._learned_hover
    assert _caption(pill) == "✕ Cancel"


def test_leaving_restores_the_learned_caption():
    pill = _pill()
    _enter(pill)
    pill.leaveEvent(QEvent(QEvent.Type.Leave))
    assert not pill._learned_hover
    assert "Luis" in _caption(pill)


def test_hover_does_not_pause_the_countdown():
    pill = _pill(duration_s=LONG)
    deadline = pill._learned_deadline
    _enter(pill)
    assert pill._learned_deadline == deadline


def test_hover_outside_the_countdown_changes_nothing():
    pill = FloatingPill()
    pill.set_state("idle")
    _enter(pill)
    assert not pill._learned_hover


def test_leaving_the_state_clears_the_hover_flag():
    # Otherwise the next countdown would open already showing "✕ Cancel".
    pill = _pill()
    _enter(pill)
    pill.set_state("idle")
    assert not pill._learned_hover


# --- painting --------------------------------------------------------------

def test_the_bar_drains_while_the_countdown_runs():
    """The drain is computed in paintEvent from the deadline, so this is the
    only place a wrong fraction would show up."""
    pill = _pill(duration_s=2.0)
    _spin(lambda: False, timeout_s=0.4)  # let the size animation settle
    first = pill.grab().toImage()
    _spin(lambda: False, timeout_s=0.3)
    assert pill._state == "learned"
    assert pill.grab().toImage() != first, "the countdown bar did not move"


def test_the_hover_caption_actually_renders():
    pill = _pill()
    _spin(lambda: False, timeout_s=0.4)
    plain = pill.grab().toImage()
    _enter(pill)
    assert pill.grab().toImage() != plain


# --- cancelling ------------------------------------------------------------

def test_a_click_cancels_the_rule_and_does_not_open_settings():
    pill = _pill()
    cancelled, settings = Spy(), Spy()
    pill.learn_cancelled.connect(cancelled)
    pill.settings_requested.connect(settings)
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    assert cancelled.count == 1, "click did not cancel"
    assert settings.count == 0, "cancel click also opened settings"


def test_cancelling_flashes_and_leaves_the_countdown():
    pill = _pill()
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    assert pill._state == "notify"
    assert pill._notify_text == "Cancelled"


def test_a_click_outside_the_countdown_still_opens_settings():
    pill = FloatingPill()
    pill.set_state("idle")
    cancelled, settings = Spy(), Spy()
    pill.learn_cancelled.connect(cancelled)
    pill.settings_requested.connect(settings)
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    assert settings.count == 1
    assert cancelled.count == 0


def test_a_jittery_click_inside_the_dead_zone_still_cancels():
    pill = _pill()
    cancelled = Spy()
    pill.learn_cancelled.connect(cancelled)
    _drag(pill, 1, 1)  # 2 px Manhattan — a resting hand, not a drag
    assert cancelled.count == 1


def test_a_real_drag_repositions_instead_of_cancelling():
    pill = _pill()
    cancelled, settings = Spy(), Spy()
    pill.learn_cancelled.connect(cancelled)
    pill.settings_requested.connect(settings)
    before = pill.frameGeometry().topLeft()
    _drag(pill, 40, 25)
    assert cancelled.count == 0, "drag cancelled the rule"
    assert settings.count == 0, "drag opened settings"
    assert pill._state == "learned", "drag ended the countdown"
    assert pill.frameGeometry().topLeft() != before, "pill did not move"


# --- expiry ----------------------------------------------------------------

def test_the_deadline_emits_learn_expired_and_flashes_saved():
    pill = _pill(duration_s=0.05)
    expired = Spy()
    pill.learn_expired.connect(expired)
    assert _spin(lambda: expired.count == 1), "countdown never expired"
    assert pill._state == "notify"
    assert pill._notify_text == "Saved"


def test_expiry_fires_exactly_once():
    pill = _pill(duration_s=0.05)
    expired = Spy()
    pill.learn_expired.connect(expired)
    assert _spin(lambda: expired.count == 1)
    _spin(lambda: False, timeout_s=0.3)
    assert expired.count == 1


def test_a_cancelled_countdown_never_expires():
    pill = _pill(duration_s=0.05)
    expired, cancelled = Spy(), Spy()
    pill.learn_expired.connect(expired)
    pill.learn_cancelled.connect(cancelled)
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    _spin(lambda: False, timeout_s=0.4)
    assert cancelled.count == 1
    assert expired.count == 0, "a cancelled rule was saved anyway"


# --- interruption ----------------------------------------------------------

def test_interrupt_drops_the_countdown_without_deciding_anything():
    pill = _pill(duration_s=0.05)
    expired, cancelled = Spy(), Spy()
    pill.learn_expired.connect(expired)
    pill.learn_cancelled.connect(cancelled)
    pill.interrupt_learned()
    assert pill._state == "idle"
    _spin(lambda: False, timeout_s=0.4)
    assert expired.count == 0, "an interrupted rule was saved"
    assert cancelled.count == 0, "an interrupted rule was reported as cancelled"


def test_interrupt_is_silent_no_flash():
    pill = _pill()
    pill.interrupt_learned()
    assert pill._state == "idle"
    assert pill._notify_text == ""


def test_interrupt_outside_the_countdown_is_harmless():
    pill = FloatingPill()
    pill.set_state("recording")
    pill.interrupt_learned()
    assert pill._state == "recording", "interrupt clobbered an unrelated state"


# --- the rest of the pill still works --------------------------------------

def test_the_ordinary_states_are_unaffected():
    pill = FloatingPill()
    for state in ("loading", "recording", "processing", "idle"):
        pill.set_state(state)
        assert pill._state == state


def test_a_flash_does_not_yank_a_later_dictation_out_of_recording():
    # The "Saved"/"Cancelled" flash overlaps the start of the next dictation
    # often enough to matter: its revert-to-idle timer must not fire over it.
    pill = _pill()
    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    assert pill._state == "notify"
    pill.set_state("recording")
    _spin(lambda: False, timeout_s=1.6)
    assert pill._state == "recording"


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
