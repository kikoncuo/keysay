"""Floating pill — horizontal capsule, Wispr-style inline bar waveform."""

import logging
import math
import random
import time
from collections import deque
from ctypes import c_void_p

logger = logging.getLogger(__name__)

from PyQt6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    pyqtProperty,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPen,
)
from PyQt6.QtWidgets import QWidget

from keysay.ui.theme import (
    Q_ACCENT,
    Q_SHADOW,
    Q_TEXT,
    Q_TEXT_SEC,
    Q_VOID,
    Q_BORDER,
    TEXT_SECONDARY,
    sans,
)

# ---------------------------------------------------------------------------
# Sizes — horizontal capsules
# ---------------------------------------------------------------------------
_IDLE_SIZE = QSize(60, 16)
_LOADING_SIZE = QSize(70, 16)
_ACTIVE_SIZE = QSize(90, 18)
_PROCESSING_SIZE = QSize(70, 16)
_NOTIFY_SIZE = QSize(100, 16)

# The "learned" capsule is taller than the rest: it carries a line of text AND
# the draining countdown bar under it. Its width is measured from the caption.
_LEARNED_H = 30

_BOTTOM_MARGIN = 40

# Waveform config
_NUM_BARS = 10
_BAR_SMOOTHING = 0.35
_BAR_DECAY = 0.85

# How long the user has to cancel a learned rule before it is saved. Long
# enough to read the caption and aim at a 30 px-tall target, short enough that
# the pill is not permanently in the way.
LEARNED_COUNTDOWN_S = 5.0

# Confirmation flash after the countdown resolves ("Saved" / "Cancelled").
_LEARNED_FLASH_MS = 1200

# Manhattan length below which press→move→release still counts as a click. The
# stock pill has NO threshold: a single 1 px jitter flips _was_drag and the
# release is swallowed. Harmless for "open settings" (the user just clicks
# again), fatal for a 5 s cancel affordance that will not come back.
_DRAG_THRESHOLD_PX = 4

# Caption words are truncated at this length. The pill is a small floating
# capsule and it is sized from the caption, so an un-truncated 40-character
# token would stretch it across the screen (StartupProgress.short_line keeps
# the same ~14-character budget for the same reason).
_MAX_RULE_WORD_CHARS = 14


def _short_word(word: str) -> str:
    """Clip one side of a rule so the caption stays pill-sized."""
    if len(word) <= _MAX_RULE_WORD_CHARS:
        return word
    return word[: _MAX_RULE_WORD_CHARS - 1] + "…"


def _overlay_collection_behavior() -> int:
    """Collection behaviour for a floating overlay visible on every Space.

    Built from named AppKit constants rather than hand-written bit shifts. The
    previous code used `1 << 9` with the comment "fullScreenAuxiliary", but
    1 << 9 is FullScreenNone (512) — FullScreenAuxiliary is 1 << 8 (256). The
    pill was therefore flagged as ineligible for full-screen Spaces, which is
    exactly why it never came back after a swipe into a full-screen app while
    ordinary Space switching worked.

    Note that setCollectionBehavior_ ASSIGNS rather than ORs, and Qt already
    sets FullScreenAuxiliary by default (258) — so the old call actively
    removed correct behaviour rather than merely failing to add it.

    The three full-screen bits are mutually exclusive; Spaces, Exposé and
    full-screen bits belong to independent groups, so this combination is legal.
    """
    from AppKit import (
        NSWindowCollectionBehaviorCanJoinAllSpaces,
        NSWindowCollectionBehaviorFullScreenAuxiliary,
        NSWindowCollectionBehaviorStationary,
    )

    behavior = (
        NSWindowCollectionBehaviorCanJoinAllSpaces      # every ordinary Space
        | NSWindowCollectionBehaviorStationary          # do not shift in Exposé
        | NSWindowCollectionBehaviorFullScreenAuxiliary  # allowed over full-screen apps
    )

    # Deliberately NOT set: NSWindowCollectionBehaviorCanJoinAllApplications.
    # Apple's header recommends it for "floating windows and system overlays",
    # but on macOS 26.5 it was MEASURED to disqualify a Regular-policy app's
    # window from other apps' full-screen Spaces: an otherwise-passing
    # configuration (level 1000, CanJoinAllSpaces|Transient|FullScreenAuxiliary,
    # non-activating panel — visible over full-screen at every sample) failed
    # at every sample the moment this bit was added. The documentation and the
    # window server disagree; the window server wins.
    return behavior

class FloatingPill(QWidget):
    """Horizontal capsule with inline bar waveform when recording."""

    settings_requested = pyqtSignal()
    # Auto-learn countdown outcomes. The pill decides nothing — it reports what
    # the user did (or did not do) and app.py owns the config.
    learn_cancelled = pyqtSignal()
    learn_expired = pyqtSignal()

    _anim_w: int = _IDLE_SIZE.width()
    _anim_h: int = _IDLE_SIZE.height()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(_IDLE_SIZE)

        self._state = "idle"
        self._drag_pos: QPoint | None = None
        self._was_drag = False
        self._press_global: QPoint | None = None

        # Animation state
        self._sweep_angle = 0.0  # loading/processing arc sweep
        self._pulse_phase = 0.0  # sinusoidal pulse
        self._dot_phase = 0.0  # processing dots animation

        # Bar waveform state
        self._bars: list[float] = [0.0] * _NUM_BARS  # current 0-1
        self._targets: list[float] = [0.0] * _NUM_BARS
        self._rms_buffer: deque[float] = deque(maxlen=40)

        # Notify state
        self._notify_text: str = ""
        self._notify_timer: QTimer | None = None
        self._tooltip_timer: QTimer | None = None
        self._progress = None
        self._ns_window = None
        # Safety net: Spaces changes and display reconfiguration can also reset
        # the window's collection behavior without any state change of ours.
        self._space_timer: QTimer | None = None

        # Optional loading text (e.g. "Downloading...")
        self._loading_text: str = ""

        # Auto-learn countdown state. The deadline is an absolute monotonic
        # instant, not a tick counter: the drain fraction is derived from it in
        # paintEvent, so a dropped frame or a stalled event loop cannot make the
        # bar disagree with when the rule is actually saved.
        self._learned_text: str = ""
        self._learned_deadline: float = 0.0
        self._learned_duration: float = LEARNED_COUNTDOWN_S
        self._learned_size = QSize(190, _LEARNED_H)
        self._learned_hover = False

        # --- size animation (center-anchored) ---
        self._size_anim = QPropertyAnimation(self, b"orbSize")
        self._size_anim.setDuration(250)
        self._size_anim.setEasingCurve(QEasingCurve.Type.OutBack)

        # Unified animation timer (60fps)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._anim_tick)

    # ------------------------------------------------------------------
    # Center-anchored size property
    # ------------------------------------------------------------------

    @pyqtProperty(QSize)
    def orbSize(self) -> QSize:  # noqa: N802
        return QSize(self._anim_w, self._anim_h)

    @orbSize.setter
    def orbSize(self, size: QSize) -> None:  # noqa: N802
        old_center = self.geometry().center()
        self._anim_w = size.width()
        self._anim_h = size.height()
        self.setFixedSize(size)
        # Keep center stable
        new_geo = self.geometry()
        new_geo.moveCenter(old_center)
        self.move(new_geo.topLeft())
        self.update()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_startup_progress(self, progress) -> None:
        """Attach the StartupProgress the tooltip reads from.

        The pill only ever showed one word, so a first run (several GB of
        downloads, then a minute of loading) was indistinguishable from a hang —
        and a hard failure looked identical to slow progress. Hovering now shows
        every step, which is done, which is running, and the remaining download.
        """
        self._progress = progress
        if self._tooltip_timer is None:
            self._tooltip_timer = QTimer(self)
            self._tooltip_timer.setInterval(1000)
            self._tooltip_timer.timeout.connect(self._refresh_tooltip)
        self._tooltip_timer.start()
        self._refresh_tooltip()

    def _refresh_tooltip(self) -> None:
        progress = getattr(self, "_progress", None)
        if progress is None:
            return
        self.setToolTip(progress.tooltip())
        if self._state == "loading":
            # Keep the pill's own caption in step with the tooltip.
            self.set_loading_text(progress.short_line())
        if progress.all_done and self._tooltip_timer is not None:
            # Stop polling once there is nothing left to report.
            self._tooltip_timer.stop()

    def set_state(self, state: str) -> None:
        """Switch visual state: 'idle', 'loading', 'recording', 'processing',
        'notify', 'learned', or 'not_ready'."""
        logger.debug("Pill state: %s -> %s", self._state, state)
        if state == self._state and state != "learned":
            # Re-entering 'learned' restarts the countdown from the new
            # deadline; every other state is idempotent.
            return
        self._loading_text = ""  # Clear loading text on state change
        if self._state == "learned" and state != "learned":
            self._learned_hover = False
        self._state = state

        # A state change resizes the window, which can drop the collection
        # behavior that keeps the pill on every Space.
        self._apply_macos_window_flags()

        self._anim_timer.stop()

        if state == "idle":
            self._animate_to(_IDLE_SIZE)

        elif state == "loading":
            self._animate_to(_LOADING_SIZE)
            self._sweep_angle = 0.0
            self._anim_timer.start()

        elif state == "recording":
            self._animate_to(_ACTIVE_SIZE)
            self._bars = [0.0] * _NUM_BARS
            self._targets = [0.0] * _NUM_BARS
            self._anim_timer.start()

        elif state == "processing":
            self._animate_to(_PROCESSING_SIZE)
            self._sweep_angle = 0.0
            self._pulse_phase = 0.0
            self._dot_phase = 0.0
            self._anim_timer.start()

        elif state == "notify":
            self._animate_to(_NOTIFY_SIZE)
            self._pulse_phase = 0.0
            self._anim_timer.start()

        elif state == "learned":
            self._animate_to(self._learned_size)
            self._anim_timer.start()

        elif state == "not_ready":
            self._animate_to(_LOADING_SIZE)
            self._sweep_angle = 0.0
            self._anim_timer.start()
            QTimer.singleShot(
                1500,
                lambda: self.set_state("loading") if self._state == "not_ready" else None,
            )

        self.update()

    def set_loading_text(self, text: str) -> None:
        """Set text to display during loading state (e.g. 'Downloading...')."""
        self._loading_text = text
        self.update()

    def show_notification(self, text: str, duration_ms: int = 2000) -> None:
        """Show a brief text notification on the pill, then revert to idle."""
        self._notify_text = text
        self.set_state("notify")
        if self._notify_timer is not None:
            self._notify_timer.stop()
        self._notify_timer = QTimer(self)
        self._notify_timer.setSingleShot(True)
        # Only fall back to idle if the flash is still what is on screen: the
        # auto-learn flashes can overlap the start of the next dictation, and
        # yanking the pill out of "recording" would look like a dropped hotkey.
        self._notify_timer.timeout.connect(
            lambda: self.set_state("idle") if self._state == "notify" else None
        )
        self._notify_timer.start(duration_ms)

    def update_waveform(self, rms_level: float) -> None:
        """Feed audio RMS to the bar waveform."""
        rms = max(0.0, min(1.0, rms_level))
        self._rms_buffer.append(rms)
        self._recompute_bar_targets()

    def save_position(self) -> tuple[int, int]:
        c = self.geometry().center()
        return c.x(), c.y()

    def restore_position(self, x: int, y: int) -> None:
        if x < 0 or y < 0:
            self._center_on_screen()
        else:
            geo = self.geometry()
            geo.moveCenter(QPoint(x, y))
            self.move(geo.topLeft())

    # ------------------------------------------------------------------
    # Auto-learn countdown
    # ------------------------------------------------------------------

    def show_learned(
        self,
        find: str,
        replace: str,
        duration_s: float = LEARNED_COUNTDOWN_S,
    ) -> None:
        """Announce a derived rule and start the cancel countdown.

        Nothing is saved here. The pill only reports the outcome —
        learn_expired when the bar drains, learn_cancelled when the user
        clicks it — because the rule belongs to the config, which app.py owns.

        `duration_s` is a parameter so tests do not have to wait 5 real seconds
        for the deadline; the app always uses the default.
        """
        self._learned_text = (
            f'Learned: “{_short_word(find)}” → “{_short_word(replace)}”'
        )
        fm = QFontMetrics(sans(11))
        self._learned_size = QSize(
            fm.horizontalAdvance(self._learned_text) + 32, _LEARNED_H
        )
        self._learned_duration = max(0.001, duration_s)
        self._learned_deadline = time.monotonic() + self._learned_duration
        self._learned_hover = False
        self.set_state("learned")

    def interrupt_learned(self) -> None:
        """Drop the countdown without deciding anything. No flash, no signal.

        A new dictation takes the pill over, and the rule the user never
        answered for is simply forgotten — neither saved nor reported as
        cancelled, because they did not cancel it.
        """
        if self._state != "learned":
            return
        self._learned_text = ""
        self.set_state("idle")

    def _end_learned(self, flash: str) -> None:
        """Leave the countdown with a confirmation flash, whatever ended it."""
        self._learned_text = ""
        self._drag_pos = None
        self._was_drag = False
        self._press_global = None
        self.show_notification(flash, _LEARNED_FLASH_MS)

    # ------------------------------------------------------------------
    # Bar target computation
    # ------------------------------------------------------------------

    def _recompute_bar_targets(self) -> None:
        if not self._rms_buffer:
            return
        latest = self._rms_buffer[-1]
        for i in range(_NUM_BARS):
            buf_idx = max(0, len(self._rms_buffer) - 1 - (i * 3 % max(1, len(self._rms_buffer))))
            sample = self._rms_buffer[buf_idx]
            mixed = sample * 0.6 + latest * 0.4
            jitter = random.uniform(-0.15, 0.15)
            self._targets[i] = max(0.0, min(1.0, mixed + jitter))

    # ------------------------------------------------------------------
    # Animation tick
    # ------------------------------------------------------------------

    def _anim_tick(self) -> None:
        if self._state == "recording":
            for i in range(_NUM_BARS):
                t = self._targets[i]
                c = self._bars[i]
                if t > c:
                    self._bars[i] = c + (t - c) * _BAR_SMOOTHING
                else:
                    self._bars[i] = c * _BAR_DECAY
                self._bars[i] = max(0.0, min(1.0, self._bars[i]))

        elif self._state in ("loading", "not_ready"):
            self._sweep_angle = (self._sweep_angle + 4) % 360.0

        elif self._state == "processing":
            self._sweep_angle = (self._sweep_angle + 5) % 360.0
            self._pulse_phase += 0.06
            self._dot_phase += 0.04

        elif self._state == "notify":
            self._pulse_phase += 0.03

        elif self._state == "learned":
            if time.monotonic() >= self._learned_deadline:
                self._end_learned("Saved")
                self.learn_expired.emit()
                return
            # No per-tick state: paintEvent derives the drain fraction from the
            # deadline, so the tick exists only to schedule the repaint.

        self.update()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _center_on_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + geo.width() // 2
        y = geo.y() + geo.height() - self.height() // 2 - _BOTTOM_MARGIN
        rect = self.geometry()
        rect.moveCenter(QPoint(x, y))
        self.move(rect.topLeft())

    def _animate_to(self, target: QSize) -> None:
        self._size_anim.stop()
        self._size_anim.setStartValue(QSize(self._anim_w, self._anim_h))
        self._size_anim.setEndValue(target)
        self._size_anim.start()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        r = h / 2  # corner radius for capsule

        if self._state == "recording":
            self._paint_recording(p, w, h, r)
        elif self._state in ("loading", "not_ready"):
            self._paint_loading(p, w, h, r)
        elif self._state == "processing":
            self._paint_processing(p, w, h, r)
        elif self._state == "notify":
            self._paint_notify(p, w, h, r)
        elif self._state == "learned":
            self._paint_learned(p, w, h, r)
        else:
            self._paint_idle(p, w, h, r)

        p.end()

    def _draw_capsule_bg(self, p: QPainter, w: float, h: float, r: float) -> None:
        """Draw the standard dark capsule background with shadow and border."""
        # Shadow
        p.setPen(Qt.PenStyle.NoPen)
        shadow = QColor(0, 0, 0, 50)
        p.setBrush(shadow)
        p.drawRoundedRect(QRectF(1, 2, w - 2, h - 2), r, r)

        # Dark fill
        p.setBrush(Q_VOID)
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        # Subtle border
        p.setPen(QPen(Q_BORDER, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), r, r)

    def _paint_idle(self, p: QPainter, w: float, h: float, r: float) -> None:
        self._draw_capsule_bg(p, w, h, r)

        # Small centered mic icon
        cx, cy = w / 2, h / 2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(Q_TEXT_SEC)
        dot_r = 2.5
        p.drawEllipse(QPointF(cx, cy - 1.5), dot_r, dot_r)
        pen = QPen(Q_TEXT_SEC, 1.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        arc_r = 4
        p.drawArc(
            QRectF(cx - arc_r, cy - 1.5 - arc_r, arc_r * 2, arc_r * 2),
            -40 * 16, -100 * 16,
        )
        p.drawLine(QPointF(cx, cy + 2.5), QPointF(cx, cy + 5))

    def _paint_loading(self, p: QPainter, w: float, h: float, r: float) -> None:
        self._draw_capsule_bg(p, w, h, r)

        if self._loading_text:
            # Text + thin animated bar at bottom
            p.setPen(QColor(Q_TEXT_SEC))
            p.setFont(sans(10))
            p.drawText(
                QRectF(8, 0, w - 16, h - 6),
                Qt.AlignmentFlag.AlignCenter,
                self._loading_text,
            )
            bar_w = w * 0.6
            bar_h = 2
            bar_x = (w - bar_w) / 2
            bar_y = h - 8
        else:
            # Thin horizontal progress indicator — animated sweep
            bar_w = w * 0.5
            bar_h = 2.5
            bar_x = w / 2 - bar_w / 2
            bar_y = h / 2 - bar_h / 2

        # Background track
        track_color = QColor(Q_BORDER)
        track_color.setAlphaF(0.3)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), bar_h / 2, bar_h / 2)

        # Moving indicator
        progress = (self._sweep_angle % 360) / 360.0
        ind_w = bar_w * 0.3
        ind_x = bar_x + progress * (bar_w - ind_w)
        p.setBrush(Q_ACCENT)
        p.drawRoundedRect(QRectF(ind_x, bar_y, ind_w, bar_h), bar_h / 2, bar_h / 2)

    def _paint_recording(self, p: QPainter, w: float, h: float, r: float) -> None:
        self._draw_capsule_bg(p, w, h, r)

        # Inline vertical bars — centered, monochrome
        cx, cy = w / 2, h / 2
        num = _NUM_BARS
        bar_spacing = 4.0
        bar_w = 2.5
        total_w = num * bar_w + (num - 1) * bar_spacing
        start_x = cx - total_w / 2
        max_bar_h = h * 0.55

        bar_color = QColor(TEXT_SECONDARY)

        for i in range(num):
            level = self._bars[i]
            bh = max(3.0, level * max_bar_h)
            bx = start_x + i * (bar_w + bar_spacing)
            by = cy - bh / 2

            bar_color.setAlphaF(0.5 + 0.5 * level)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bar_color)
            p.drawRoundedRect(QRectF(bx, by, bar_w, bh), bar_w / 2, bar_w / 2)

    def _paint_processing(self, p: QPainter, w: float, h: float, r: float) -> None:
        pulse = 0.6 + 0.4 * math.sin(self._pulse_phase)

        self._draw_capsule_bg(p, w, h, r)

        # Subtle accent tint
        tint = QColor(Q_ACCENT)
        tint.setAlphaF(0.06 * pulse)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint)
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        # Three animated dots
        cx, cy = w / 2, h / 2
        p.setPen(Qt.PenStyle.NoPen)
        for i, dx in enumerate((-8, 0, 8)):
            phase = self._dot_phase + i * 0.7
            dot_alpha = 0.3 + 0.7 * (0.5 + 0.5 * math.sin(phase * math.pi * 2))
            dot_c = QColor(Q_TEXT)
            dot_c.setAlphaF(dot_alpha)
            p.setBrush(dot_c)
            p.drawEllipse(QPointF(cx + dx, cy), 2.5, 2.5)

    def _paint_notify(self, p: QPainter, w: float, h: float, r: float) -> None:
        self._draw_capsule_bg(p, w, h, r)

        # Subtle accent tint
        tint = QColor(Q_ACCENT)
        tint.setAlphaF(0.08)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint)
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        # Text
        p.setPen(QColor(Q_TEXT))
        p.setFont(sans(11))
        p.drawText(
            QRectF(8, 0, w - 16, h),
            Qt.AlignmentFlag.AlignCenter,
            self._notify_text,
        )

    def _paint_learned(self, p: QPainter, w: float, h: float, r: float) -> None:
        self._draw_capsule_bg(p, w, h, r)

        # Subtle accent tint — same recipe as _paint_notify.
        tint = QColor(Q_ACCENT)
        tint.setAlphaF(0.08)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint)
        p.drawRoundedRect(QRectF(0, 0, w, h), r, r)

        # Hovering swaps the caption for the action the click will perform. The
        # width is deliberately NOT recomputed: a capsule that resized under the
        # cursor could slide out from under it and cancel the hover.
        caption = "✕ Cancel" if self._learned_hover else self._learned_text
        p.setPen(QColor(Q_TEXT))
        p.setFont(sans(11))
        p.drawText(
            QRectF(12, 1, w - 24, h - 8),
            Qt.AlignmentFlag.AlignCenter,
            caption,
        )

        # Countdown bar: anchored left, drains rightward. Hovering does not
        # pause it — the caption is a label for the click, not a state change.
        remaining = max(
            0.0,
            min(1.0, (self._learned_deadline - time.monotonic()) / self._learned_duration),
        )
        bar_x, bar_h = 12.0, 3.0
        bar_w = w - 24.0
        bar_y = h - 7.0
        track = QColor(Q_BORDER)
        track.setAlphaF(0.3)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), bar_h / 2, bar_h / 2)
        p.setBrush(Q_ACCENT)
        p.drawRoundedRect(
            QRectF(bar_x, bar_y, bar_w * remaining, bar_h), bar_h / 2, bar_h / 2
        )

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._drag_pos = self._press_global - self.frameGeometry().topLeft()
            self._was_drag = False
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            if (
                not self._was_drag
                and self._press_global is not None
                and (event.globalPosition().toPoint()
                     - self._press_global).manhattanLength() < _DRAG_THRESHOLD_PX
            ):
                # Inside the dead zone this is still a click, not a drag: a
                # hand resting on the trackpad moves a pixel or two between
                # press and release, which used to swallow the release.
                event.accept()
                return
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            self._was_drag = True
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._state == "learned"
            and not self._was_drag
        ):
            # During the countdown a click means "cancel", never "open
            # settings" — the user is answering the caption in front of them.
            # A real drag still falls through, so the pill stays repositionable.
            self._end_learned("Cancelled")
            self.learn_cancelled.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and not self._was_drag:
            self.settings_requested.emit()
        self._drag_pos = None
        self._was_drag = False
        self._press_global = None

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._state == "learned":
            self._learned_hover = True
            self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._learned_hover:
            self._learned_hover = False
            self.update()
        super().leaveEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        self.settings_requested.emit()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.pos().x() <= 0 and self.pos().y() <= 0:
            self._center_on_screen()
        self._apply_macos_window_flags()
        self._start_space_watchdog()

    def _start_space_watchdog(self) -> None:
        """Re-assert the overlay behaviour periodically.

        Kept as a cheap safety net for Space switches and display
        reconfiguration, which have no Qt signal to hook. Note that the original
        justification — Qt rebuilding the NSWindow on resize — could not be
        reproduced: hide()/show(), setFixedSize and setWindowFlags all left the
        level and collection behaviour untouched on Qt 6.10. So this guards
        against something not yet demonstrated; it is retained because the poll
        is a few ObjC calls every 3 s, not because the failure is confirmed.
        """
        if self._space_timer is not None:
            return
        self._space_timer = QTimer(self)
        self._space_timer.setInterval(3000)
        self._space_timer.timeout.connect(self._apply_macos_window_flags)
        self._space_timer.start()

    def _apply_macos_window_flags(self) -> None:
        """Make the pill float above all apps and appear on all desktops.

        Re-applied rather than set once. The pill resizes on every state change
        (setFixedSize in _animate_to), and Qt can rebuild the native NSWindow
        underneath — taking collectionBehavior with it, at which point the pill
        stops following the user across Spaces and appears to vanish when they
        switch desktop. Re-asserting is a handful of cheap ObjC calls, so the
        safe thing is to do it whenever the window may have changed.
        """
        if QGuiApplication.platformName() != "cocoa":
            # Under the offscreen QPA (how the pill is tested) winId() is a
            # QOffscreenWindow, not an NSView, and objc.objc_object() on it
            # SEGFAULTS — measured: `set_state("loading")` alone killed the
            # interpreter with signal 11. A try/except cannot catch that, so the
            # platform has to be checked before the bridge is touched at all.
            return
        try:
            import objc
            from AppKit import NSStatusWindowLevel
            # Get the NSView from the Qt winId, then get its NSWindow
            view_ptr = self.winId()
            if view_ptr is None:
                return
            ns_view = objc.objc_object(c_void_p=view_ptr.__int__())
            ns_window = ns_view.window()
            if ns_window is None:
                return
            ns_window.setLevel_(NSStatusWindowLevel)
            ns_window.setCollectionBehavior_(_overlay_collection_behavior())
            # REQUIRED for full-screen visibility, not just focus hygiene. A
            # Regular-policy app's window is only admitted to another app's
            # full-screen Space when the non-activating panel bit is set —
            # measured on macOS 26.5: identical configs pass with it and fail
            # without it. (Electron reaches the same conclusion: its "panel"
            # windows override styleMask to force this bit, which is how
            # Granola's and Wispr Flow's overlays survive the swipe.) It also
            # stops the pill stealing focus from the app being dictated into.
            ns_window.setStyleMask_(ns_window.styleMask() | (1 << 7))
            ns_window.setIgnoresMouseEvents_(False)
            ns_window.setHidesOnDeactivate_(False)
            self._ns_window = ns_window
        except Exception as e:
            # Fallback: try the old approach
            try:
                from AppKit import NSApp, NSStatusWindowLevel
                for window in NSApp.windows():
                    frame = window.frame()
                    geo = self.frameGeometry()
                    if (abs(frame.size.width - geo.width()) < 5
                            and abs(frame.size.height - geo.height()) < 5):
                        window.setLevel_(NSStatusWindowLevel)
                        window.setCollectionBehavior_(_overlay_collection_behavior())
                        window.setStyleMask_(window.styleMask() | (1 << 7))
                        window.setIgnoresMouseEvents_(False)
                        window.setHidesOnDeactivate_(False)
                        self._ns_window = window
                        break
            except Exception:
                pass
