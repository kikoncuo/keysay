"""Bounded Accessibility reads for the auto-learn edit watcher.

Deliberately narrow: the watcher only ever needs to know what the text around
OUR paste looks like now, so this module reads a window of
len(pasted) + 2 * READ_MARGIN characters anchored on the caret, and nothing
else. There is no whole-document read anywhere in this file.

Measured facts that shaped it:

  - AXStringForRange over a small range is the only read style that works in
    Slack/Electron composers, and at 0.12 ms it is also the cheapest read
    everywhere else (TextEdit, Notes, Chrome <textarea>). There is deliberately
    no AXValue fallback: AXValue hands us the entire document, which is both
    slower and far more of the user's text than we are allowed to look at.

  - Chromium/Electron apps build no usable AX tree until AXManualAccessibility
    is set on the application element, and then need ~3 s to finish building
    it. Setting it on a failed capture costs us this dictation and buys the
    next one — a 3 s blocking wait on the paste path is not affordable.

  - Google Docs renders text to a canvas: its web area exposes only zero-width
    spaces with an AXDescription of "Document content". Nothing readable is ever
    there, so it is never watched — silently, because there is nothing the user
    could do about it.

  - An empty Slack composer answers AXNumberOfCharacters with 1, and an empty
    Chromium contenteditable with 0. Neither is a Google Docs signature; both
    mean the paste has not landed yet. See is_google_docs / paste_is_visible.

Every exit from capture(), and every failed read, is reported through
autolearn.diag — the channel app.py points at debug.log. logger.debug is not
enough: the packaged app installs no file handler, so this module ran blind.

Privacy contract: reads are bounded as above, the text is returned to the
watcher and held in memory for at most 20 s, and nothing read here is ever
written to disk.

No PyQt6 import here (or anywhere in keysay.autolearn) — the watcher thread
calls into this module, and touching Qt off the main thread segfaulted the app.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from keysay.autolearn.diag import dbg

logger = logging.getLogger(__name__)

# How much context on each side of the pasted text the watcher may look at.
# Enough to survive a caret read that is one paste-length stale (see
# read_window), small enough that we never hold a meaningful amount of the
# user's document.
READ_MARGIN = 200

# AXError codes that mean the element (or its app) is gone for good. Anything
# in here stops the watcher rather than being retried: the user closed the
# window, quit the app, or navigated away, and no later poll can succeed.
AX_ERROR_INVALID_ELEMENT = -25202
AX_ERROR_INVALID_OBSERVER = -25203
AX_ERROR_CANNOT_COMPLETE = -25204
AX_ERROR_API_DISABLED = -25211

_DEAD_ERRORS = frozenset({
    AX_ERROR_INVALID_ELEMENT,
    AX_ERROR_INVALID_OBSERVER,
    AX_ERROR_CANNOT_COMPLETE,
    AX_ERROR_API_DISABLED,
})

# Roles that must never be watched, whatever else they expose.
_SECURE_ROLES = frozenset({"AXSecureTextField"})

# Google Docs' canvas editor, identified by its web area's AXDescription. The
# character count it reports is NOT a usable second signature — see
# is_google_docs.
_GDOCS_DESCRIPTIONS = ("document content",)


def _ax():
    """Import the AX entry points, from whichever module this pyobjc build has.

    Duplicated from keysay.paste.paster on purpose: paster imports this module
    to record a capture, so the dependency cannot point the other way.
    """
    try:
        from ApplicationServices import (
            AXUIElementCreateApplication,
            AXUIElementCopyAttributeValue,
            AXUIElementCopyParameterizedAttributeValue,
            AXUIElementSetAttributeValue,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
        )
    except ImportError:
        from Quartz import (
            AXUIElementCreateApplication,
            AXUIElementCopyAttributeValue,
            AXUIElementCopyParameterizedAttributeValue,
            AXUIElementSetAttributeValue,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
        )
    from CoreFoundation import CFRange

    return (
        AXUIElementCreateApplication,
        AXUIElementCopyAttributeValue,
        AXUIElementCopyParameterizedAttributeValue,
        AXUIElementSetAttributeValue,
        AXValueCreate,
        AXValueGetValue,
        kAXValueCFRangeType,
        CFRange,
    )


@dataclass
class AXCapture:
    """Everything needed to re-find our paste later, and nothing more.

    Held in memory only, for the lifetime of one watcher (<= 20 s). `element`
    is a live AXUIElementRef: it stays valid as long as the field exists, which
    is exactly the condition we want to stop watching on.
    """

    element: object
    caret_range: tuple[int, int]
    pasted_text: str
    bundle_id: str | None
    app_name: str


# --- primitive reads -------------------------------------------------------


def _get(element, attribute) -> tuple[int, object]:
    """Read one AX attribute. Returns (err, value); err != 0 means no value."""
    try:
        _, AXCopy, _, _, _, _, _, _ = _ax()
        return AXCopy(element, attribute, None)
    except Exception as exc:
        logger.debug("AX read of %s failed: %s", attribute, exc)
        return AX_ERROR_CANNOT_COMPLETE, None


def _str_attr(element, attribute) -> str | None:
    err, val = _get(element, attribute)
    return str(val) if err == 0 and val is not None else None


def _int_attr(element, attribute) -> int | None:
    err, val = _get(element, attribute)
    if err != 0 or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def element_alive(element) -> bool:
    """Cheapest possible liveness probe (~0.1 ms): can it still answer AXRole?

    A destroyed element answers kAXErrorInvalidUIElement (-25202); an app that
    has quit answers kAXErrorCannotComplete (-25204). Either way the watcher
    must stop — the text it was watching no longer exists.
    """
    err, _ = _get(element, "AXRole")
    if err in _DEAD_ERRORS:
        return False
    # Every live element answers AXRole; anything else is treated as gone too,
    # since a reader that cannot even name the element cannot read its text.
    return err == 0


def caret_location(element) -> tuple[int, int] | None:
    """Read AXSelectedTextRange as (location, length).

    Read immediately after the paste this is the insertion point, i.e. the end
    of the text we just inserted (measured on TextEdit, Notes, Chrome and
    Slack). In a Chromium app it may still be the *pre*-paste caret; see
    read_window for why that costs nothing.
    """
    _, _, _, _, _, AXValueGetValue, kAXValueCFRangeType, _ = _ax()
    err, value = _get(element, "AXSelectedTextRange")
    if err != 0 or value is None:
        return None
    try:
        ok, r = AXValueGetValue(value, kAXValueCFRangeType, None)
    except Exception as exc:
        logger.debug("AXSelectedTextRange unwrap failed: %s", exc)
        return None
    if not ok or r is None:
        return None
    if isinstance(r, tuple):
        return int(r[0]), int(r[1])
    return int(r.location), int(r.length)


def read_range(element, start: int, length: int) -> str | None:
    """AXStringForRange over a clamped range. None when the read fails.

    Clamping against AXNumberOfCharacters matters: several apps return an error
    instead of truncating when the range runs off the end of the document, and
    the document shrinks whenever the user deletes something — which is the
    common case for the edits we are here to observe.
    """
    try:
        (
            _,
            _,
            AXCopyParam,
            _,
            AXValueCreate,
            _,
            kAXValueCFRangeType,
            CFRange,
        ) = _ax()
    except Exception as exc:
        logger.debug("AX range import failed: %s", exc)
        return None

    n_chars = _int_attr(element, "AXNumberOfCharacters")
    if n_chars is not None:
        start = max(0, min(start, n_chars))
        length = max(0, min(length, n_chars - start))
    else:
        start = max(0, start)
        length = max(0, length)
    if length == 0:
        return ""

    try:
        cf_range = AXValueCreate(kAXValueCFRangeType, CFRange(start, length))
        err, val = AXCopyParam(element, "AXStringForRange", cf_range, None)
    except Exception as exc:
        logger.debug("AXStringForRange failed: %s", exc)
        return None
    if err != 0 or val is None:
        return None
    return str(val)


def window_bounds(caret: int, pasted_len: int) -> tuple[int, int]:
    """Fixed character window around our paste: (start, length).

    Anchored on the caret *as read at paste time* and never recomputed, so the
    watcher compares like with like on every poll.

    The margin absorbs a stale caret. If the caret we got was the pre-paste one
    (Chromium applies edits asynchronously), the real text sits one paste-length
    to the right of where we think — still inside the window for any paste up to
    READ_MARGIN characters, which is every dictation that fits a sentence.
    """
    start = max(0, caret - pasted_len - READ_MARGIN)
    length = pasted_len + 2 * READ_MARGIN
    return start, length


def read_window(capture: AXCapture) -> str | None:
    """Read the bounded window described by a capture. None when unreadable."""
    start, length = window_bounds(capture.caret_range[0], len(capture.pasted_text))
    return read_range(capture.element, start, length)


def make_reader(capture: AXCapture) -> Callable[[], str | None]:
    """Build the zero-argument reader the watcher polls.

    Three return values, and the watcher treats each differently:

      * text   — a window to compare;
      * ""     — nothing there YET; poll again (see below);
      * None   — stop watching, for good.

    An empty window means opposite things before and after the first successful
    read. The first poll happens at POLL_INTERVAL_S = 1.0 s and a Chromium Cmd+V
    is applied asynchronously ~0.6 s after the keystroke (measured, see
    watcher.py) — margin enough on a warm composer, not obviously enough on a
    cold one. Treating that first empty read as terminal, which this reader used
    to do, ends the watch at poll 1 and auto-learn can never fire in Slack.
    Once text HAS been seen, an empty window is the opposite situation: the
    field lost our paste (the user sent the message, or closed the document) and
    no later poll can recover it.

    Returning None for a dead element or a failed read is unchanged: the watcher
    cannot tell those apart usefully — but the log now can, which is the whole
    point of the four lines below.
    """
    # Closure state rather than a flag on the capture: the capture is a record
    # of the paste and outlives no more than one reader, but it is also handed
    # around (paster keeps it), and this is nobody else's business.
    seen_text = False

    def read() -> str | None:
        nonlocal seen_text
        if not element_alive(capture.element):
            dbg("read: element is gone (AXRole refused)")
            return None
        window = read_window(capture)
        if window is None:
            dbg("read: window unreadable (AXStringForRange failed)")
            return None
        if not window:
            if not seen_text:
                dbg("read: window still empty — the paste has not landed yet")
                return ""
            # Not covered by the liveness probe: measured on TextEdit, closing
            # the document leaves the element answering AXRole happily while
            # AXNumberOfCharacters drops to 0.
            dbg("read: window empty (the field no longer holds any text)")
            return None
        seen_text = True
        return window

    return read


# --- support checks (run once, at capture time) ----------------------------


def is_secure(element) -> bool:
    """Password fields are never watched — not read, not journalled, ever."""
    role = _str_attr(element, "AXRole")
    subrole = _str_attr(element, "AXSubrole")
    return role in _SECURE_ROLES or subrole in _SECURE_ROLES


def is_google_docs(element) -> bool:
    """Detect the Google Docs canvas editor, which exposes no real text.

    Its web area answers AXDescription "Document content" and holds only the
    zero-width spaces Docs uses as a hidden input, so there is never anything
    readable there and it is never watched.

    This used to accept a second signature — AXNumberOfCharacters <= 2 while we
    pasted more than that — and that signature was wrong. MEASURED on this
    machine: Slack's empty message composer answers AXNumberOfCharacters with 1
    and an empty Chromium contenteditable answers 0. So every Electron or Chrome
    target that had not applied our Cmd+V by the time capture() ran was filed as
    the Google Docs canvas and dropped, silently and for good — while the run
    that was about to become readable a few hundred ms later was exactly the run
    we wanted.

    Docs is now recognised by its description alone. If a Docs build ever hides
    that too, the cost is one watcher reading two zero-width spaces for 20 s and
    learning nothing, which the log names ("derive=no-words"); the cost of the
    old signature was the whole feature in Slack.
    """
    desc = (_str_attr(element, "AXDescription") or "").casefold()
    return any(marker in desc for marker in _GDOCS_DESCRIPTIONS)


def paste_is_visible(element, pasted_len: int) -> bool:
    """Is the text we just pasted in the field yet? REPORTED, never enforced.

    A field holding fewer characters than we pasted cannot be holding our paste
    — in a Chromium app that is the normal state for the first few hundred ms
    after Cmd+V, since the keystroke is posted and applied asynchronously while
    capture() runs on the paste path where it must not block.

    It is deliberately not a reason to refuse the capture. The read window is
    already sized to survive a caret that is one paste-length stale (see
    window_bounds), so a capture taken this early still covers the text once it
    lands, and the watcher's baseline is taken a second later anyway — by which
    time it has. Refusing here would throw away a perfectly usable capture; that
    is precisely the mistake is_google_docs used to make.

    What it is for is the log: "capture ok but the field is shorter than the
    paste" and "capture ok and the paste is already there" are different
    situations, and a watch that then learns nothing means different things in
    each.
    """
    n_chars = _int_attr(element, "AXNumberOfCharacters")
    return n_chars is None or n_chars >= pasted_len


def _enable_manual_accessibility(ax_app) -> None:
    """Ask a Chromium/Electron app to build its AX tree.

    Native apps answer kAXErrorAttributeUnsupported and nothing happens, so
    this is safe to try on anything. Electron needs ~3 s afterwards, which is
    why the capture that triggered it is abandoned rather than waited on.
    """
    try:
        _, _, _, AXSet, _, _, _, _ = _ax()
        AXSet(ax_app, "AXManualAccessibility", True)
    except Exception as exc:
        logger.debug("AXManualAccessibility set failed: %s", exc)


def capture(target_app, pasted_text: str) -> AXCapture | None:
    """Record where a paste landed, or None when the target must not be watched.

    Called on the paste path, so it must not block: every branch here is a
    handful of AX round trips (~0.1 ms each) with no sleeps.

    Returns None when the field is secure, is the Google Docs canvas, exposes no
    caret, or cannot be read at all (Electron before its tree exists — the
    AXManualAccessibility flag set here makes the *next* dictation work).

    A field that is merely still EMPTY is captured anyway: see paste_is_visible.

    Every one of those exits is reported through autolearn.diag. They all used
    to look identical from outside: no capture, no watcher, no log line, and no
    way to tell "password field" from "Slack had not applied the paste yet".
    """
    if not pasted_text:
        return None

    try:
        AXCreate, _, _, _, _, _, _, _ = _ax()
        from AppKit import NSWorkspace

        app = target_app
        if app is None:
            app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            dbg("capture: no target app")
            return None

        pid = app.processIdentifier()
        app_name = app.localizedName() or "unknown"
        bundle_id = app.bundleIdentifier()

        ax_app = AXCreate(pid)
        err, element = _get(ax_app, "AXFocusedUIElement")
        if err != 0 or element is None:
            dbg(f"capture: no focused element in {app_name} (err={err})")
            return None

        if is_secure(element):
            dbg(f"capture: secure field in {app_name} — never watched")
            return None
        if is_google_docs(element):
            dbg(f"capture: Google Docs canvas in {app_name} — nothing readable")
            return None

        caret = caret_location(element)
        if caret is None:
            # No caret means no anchor for the bounded read, and a whole-value
            # read is not on the table. Nothing to watch.
            dbg(f"capture: no caret in {app_name}")
            return None

        found = AXCapture(
            element=element,
            caret_range=caret,
            pasted_text=pasted_text,
            bundle_id=bundle_id,
            app_name=app_name,
        )
        window = read_window(found)
        if window is None:
            # Electron before its tree exists. Nothing to anchor on, so this
            # dictation is lost and the flag buys the next one.
            dbg(
                f"capture: window unreadable in {app_name} — "
                f"enabling AXManualAccessibility"
            )
            _enable_manual_accessibility(ax_app)
            return None
        start, length = window_bounds(caret[0], len(pasted_text))
        dbg(
            f"capture: ok app={app_name} caret={caret[0]} "
            f"pasted_len={len(pasted_text)} window=({start},{length}) "
            f"window_len={len(window)} "
            f"paste_visible={paste_is_visible(element, len(pasted_text))}"
        )
        return found

    except Exception as exc:
        logger.debug("autolearn capture failed: %s", exc)
        dbg(f"capture: raised {type(exc).__name__}")
        return None
