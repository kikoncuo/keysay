"""System-wide text insertion using macOS Accessibility API.

Primary path: AX insertion via AXSelectedText (works for native + many web fields).
Fallback: clipboard + Cmd+V (only when AX fails, target app must be focused).

An AX insert is only believed once it has been read back: the Chromium family
returns success without inserting anything, which lost whole dictations. See
insertion_verdict().

Neither insertion path works without Accessibility trust, and macOS reports
that failure nowhere — see ax_trusted(). Every path therefore checks trust
first and says "no_permission" rather than "pasted".

Returns status: "pasted", "clipboard", "no_permission", or "failed".
"""

import logging
import os
import re
import time

logger = logging.getLogger(__name__)

_DBG_PATH = os.path.expanduser("~/Library/Application Support/keysay/debug.log")


def _dbg(msg: str):
    """Write directly to debug log (survives PyInstaller stderr redirect)."""
    try:
        with open(_DBG_PATH, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [paster] {msg}\n")
            f.flush()
    except Exception:
        pass


def _import_ax():
    """Import AX functions from the correct module."""
    try:
        from ApplicationServices import (
            AXUIElementCreateApplication,
            AXUIElementCopyAttributeValue,
            AXUIElementSetAttributeValue,
        )
        return AXUIElementCreateApplication, AXUIElementCopyAttributeValue, AXUIElementSetAttributeValue
    except ImportError:
        from Quartz import (
            AXUIElementCreateApplication,
            AXUIElementCopyAttributeValue,
            AXUIElementSetAttributeValue,
        )
        return AXUIElementCreateApplication, AXUIElementCopyAttributeValue, AXUIElementSetAttributeValue


# How long a trust answer is reused. Deliberately short: trust is read once per
# paste and the TCC lookup is not free, but the failure this whole check exists
# for is trust going from true to FALSE inside a running session — replacing a
# running app's bundle with a differently-signed build invalidates its grant
# while System Settings still shows the toggle on — so the answer must be able
# to change without a restart.
_TRUST_TTL_S = 1.0

# (monotonic timestamp, answer) of the last real lookup, or None.
_trust_cache: tuple[float, bool] | None = None


def _ax_is_process_trusted() -> bool:
    """Read AXIsProcessTrusted() with no caching.

    The symbol lives in ApplicationServices on most pyobjc builds and in Quartz
    on others, so both are tried — the same two-source import the permissions
    dialog needs, which is why check_accessibility() there now calls this.

    When neither source answers we return True. "Trusted" is what every caller
    assumed before this check existed, so a pyobjc build we cannot query costs
    nothing; answering False would refuse to paste on evidence we do not have.

    The catch is deliberately Exception, not ImportError. This function is read
    on every paste from _on_transcription_done, a queued pyqtSlot with no
    try/except around it, and an exception escaping a queued slot aborts the
    process (SIGABRT, exit 134) rather than degrading the paste. A broken
    pyobjc build, an objc.error from the bridge or a future signature change
    must cost us the trust answer, never the app.
    """
    try:
        from ApplicationServices import AXIsProcessTrusted
        return bool(AXIsProcessTrusted())
    except Exception as exc:
        logger.debug("ApplicationServices.AXIsProcessTrusted unusable: %s", exc)
    try:
        from Quartz import AXIsProcessTrusted
        return bool(AXIsProcessTrusted())
    except Exception as exc:
        logger.debug("Quartz.AXIsProcessTrusted unusable: %s", exc)
    logger.debug("AXIsProcessTrusted unreachable — assuming trusted")
    return True


def ax_trusted(force: bool = False) -> bool:
    """Is this process trusted for Accessibility right now?

    This is the one thing the paste path cannot find out any other way.
    CGEventPost returns nothing, and the window server discards a synthetic
    Cmd+V from an untrusted process without an error, a log line or a failed
    return code — the app spent a whole session reporting "pasted" while
    nothing was ever inserted and every dictation only reached the clipboard.

    Args:
        force: Skip the cache. Callers that poll for a permission being granted
            (the permissions dialog) need the live value, not a second-old one.
    """
    global _trust_cache
    now = time.monotonic()
    if not force and _trust_cache is not None:
        stamped, cached = _trust_cache
        if now - stamped < _TRUST_TTL_S:
            return cached
    value = _ax_is_process_trusted()
    _trust_cache = (now, value)
    return value


def _activate_app(app) -> None:
    """Bring a saved NSRunningApplication back to the foreground."""
    if app is None:
        return
    try:
        app.activateWithOptions_(1 << 1)  # NSApplicationActivateIgnoringOtherApps
        time.sleep(0.15)  # Wait for focus to settle
    except Exception as e:
        logger.debug("Failed to activate app: %s", e)


def _get_clipboard() -> str | None:
    """Read the current clipboard text."""
    try:
        from AppKit import NSPasteboard, NSPasteboardTypeString
        pb = NSPasteboard.generalPasteboard()
        return pb.stringForType_(NSPasteboardTypeString)
    except Exception:
        return None


def _copy_to_clipboard(text: str):
    """Copy text to the system clipboard."""
    from AppKit import NSPasteboard, NSPasteboardTypeString

    pb = NSPasteboard.generalPasteboard()
    pb.clearContents()
    pb.setString_forType_(text, NSPasteboardTypeString)


def _import_ax_range():
    """Import the pieces needed for a bounded (parameterized) text read.

    Kept apart from _import_ax: these live in different modules depending on
    the pyobjc build, and a missing one must only cost us the bounded read,
    never break insertion.
    """
    try:
        from ApplicationServices import (
            AXUIElementCopyParameterizedAttributeValue,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
        )
    except ImportError:
        from Quartz import (
            AXUIElementCopyParameterizedAttributeValue,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
        )
    from CoreFoundation import CFRange

    return (
        AXUIElementCopyParameterizedAttributeValue,
        AXValueCreate,
        AXValueGetValue,
        kAXValueCFRangeType,
        CFRange,
    )


# How much of the surrounding document the read-back looks at, on each side of
# the insertion. Deliberately small: confirming our own paste needs no more of
# the user's text than the paste itself plus a margin for caret slop.
_VERIFY_MARGIN = 64

# Chromium web views apply AX writes asynchronously — the AX probes only saw a
# settled value ~0.6 s after the write. Polling instead of a flat sleep keeps
# the working path free: a native field verifies on the first read and pays
# nothing, only the broken path spends the whole budget before falling back.
_VERIFY_BUDGET_S = 0.5
_VERIFY_POLL_S = 0.08

_VERIFY_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def insertion_verdict(
    inserted: str, readback: str | None, before: str | None = None
) -> str:
    """Decide whether an AX insert that *reported* success actually landed.

    Pure, so it can be exercised without AX. `readback` is the text read back
    from the focused element after the write (None when the read itself
    failed); `before` is the same read taken before the write, when available.

    Returns:
        "verified" — the inserted text is present in the read-back.
        "missing"  — the read worked and the text is not there. This is the
                     Chromium family (Chrome, Slack, Teams, Dia, WhatsApp):
                     AXUIElementSetAttributeValue(AXSelectedText) returns
                     err == 0 without inserting anything, so the dictation was
                     silently dropped and we must use Cmd+V instead.
        "unknown"  — nothing could be read back, so the insert can be neither
                     confirmed nor refuted.

    An unchanged read-back is "missing" whatever the text says. Without that,
    dictating the same phrase twice in a row into a Chromium app would verify
    off the *previous* paste — which sits exactly at the caret, where ours
    would have gone — and be lost silently.

    Comparison is on casefolded word tokens rather than the raw string. Rich
    editors rewrite what they receive — smart quotes, dash substitution,
    whitespace normalisation, autocapitalisation — and every one of those would
    read as "missing" on a substring test. A false "missing" costs the user a
    duplicated paste, so the check is deliberately the loose one.
    """
    if readback is None:
        return "unknown"
    if before is not None and readback == before:
        return "missing"

    want = [t.casefold() for t in _VERIFY_TOKEN_RE.findall(inserted)]
    if not want:
        # Punctuation or whitespace only: no tokens to match on, so fall back
        # to a literal search. Nothing at all to look for counts as verified.
        probe = inserted.strip()
        if not probe:
            return "verified"
        return "verified" if probe in readback else "missing"

    got = [t.casefold() for t in _VERIFY_TOKEN_RE.findall(readback)]
    n = len(want)
    for i in range(len(got) - n + 1):
        if got[i:i + n] == want:
            return "verified"
    return "missing"


def _read_ax_value(focused) -> str | None:
    """Read the element's whole value. Used transiently, never logged."""
    try:
        _, AXCopy, _ = _import_ax()
        err, val = AXCopy(focused, "AXValue", None)
        if err == 0 and val is not None:
            return str(val)
    except Exception as e:
        logger.debug("AXValue read failed: %s", e)
    return None


def _read_back_near_caret(focused, inserted_len: int) -> str | None:
    """Read the text around the caret, bounded to the insertion plus a margin.

    Falls back to the element's whole AXValue when the parameterized read is
    unsupported — many fields expose AXValue and nothing else.
    """
    try:
        _, AXCopy, _ = _import_ax()
        (
            AXCopyParam,
            AXValueCreate,
            AXValueGetValue,
            kAXValueCFRangeType,
            CFRange,
        ) = _import_ax_range()

        err, sel = AXCopy(focused, "AXSelectedTextRange", None)
        caret = None
        if err == 0 and sel is not None:
            ok, r = AXValueGetValue(sel, kAXValueCFRangeType, None)
            if ok and r is not None:
                caret = int(r[0]) if isinstance(r, tuple) else int(r.location)

        if caret is not None:
            # The insert ends at the caret, so start a margin before where it
            # began; the whole inserted text sits inside the window with slack
            # on both sides and can never be clipped by it.
            start = max(0, caret - inserted_len - _VERIFY_MARGIN)
            length = inserted_len + 2 * _VERIFY_MARGIN
            err, n_chars = AXCopy(focused, "AXNumberOfCharacters", None)
            if err == 0 and n_chars is not None:
                # Several apps error out rather than truncate when the range
                # runs past the end of the document.
                n_chars = int(n_chars)
                start = min(start, n_chars)
                length = max(0, min(length, n_chars - start))
            cf_range = AXValueCreate(kAXValueCFRangeType, CFRange(start, length))
            err, val = AXCopyParam(focused, "AXStringForRange", cf_range, None)
            if err == 0 and val is not None:
                return str(val)
    except Exception as e:
        logger.debug("bounded read-back failed: %s", e)

    return _read_ax_value(focused)


def _poll_verify(text: str, reader, before: str | None = None) -> str:
    """Re-read until the insert is confirmed or the time budget runs out.

    Measured end to end: TextEdit verifies on the first read (~100 ms for the
    whole AX insert), Chrome never verifies and spends the full budget
    (~575 ms) before handing over to Cmd+V — the path that used to lose the
    dictation outright, so the wait buys the text back.
    """
    deadline = time.time() + _VERIFY_BUDGET_S
    while True:
        verdict = insertion_verdict(text, reader(), before)
        if verdict == "verified" or time.time() >= deadline:
            return verdict
        time.sleep(_VERIFY_POLL_S)


# Apps where an AX insert reported success while inserting nothing. The
# Chromium lie is a property of the app, not of the moment, so once it has
# been caught every later AX attempt there would spend the full verification
# budget (~0.5 s, on the Qt main thread) only to fall back to Cmd+V again —
# a half-second freeze added to every paste into Chrome or Slack. Remember
# the bundle and skip straight to the fallback. Session-scoped on purpose:
# an app update between launches could fix its accessibility tree.
_AX_INSERT_BROKEN: set[str] = set()


def _insert_via_accessibility(text: str, target_app=None) -> bool:
    """Try to insert text at the cursor using the Accessibility API.

    Uses the target app's PID (captured at hotkey press time) to find the
    focused element, regardless of which app is currently frontmost.
    """
    try:
        from AppKit import NSWorkspace

        # Use target app if provided, otherwise try frontmost
        if target_app is not None:
            running = target_app
        else:
            running = NSWorkspace.sharedWorkspace().frontmostApplication()
            if running is None:
                return False
        pid = running.processIdentifier()
        app_name = running.localizedName() or "unknown"
        try:
            bundle_id = running.bundleIdentifier()
        except Exception:
            bundle_id = None

        if bundle_id and bundle_id in _AX_INSERT_BROKEN:
            _dbg(f"AX: skipping insert in {app_name} — read-back already "
                 f"caught {bundle_id} claiming success without inserting")
            return False

        AXCreate, AXCopy, AXSet = _import_ax()

        _dbg(f"AX: targeting {app_name} (pid={pid})")

        ax_app = AXCreate(pid)

        err, focused = AXCopy(ax_app, "AXFocusedUIElement", None)
        if err != 0 or focused is None:
            _dbg(f"AX: no focused element in {app_name} (err={err})")
            return False

        # Log the role for debugging (but don't skip any type)
        err, role = AXCopy(focused, "AXRole", None)
        role_str = str(role) if err == 0 and role is not None else "unknown"
        _dbg(f"AX: focused role={role_str} in {app_name}")

        # Try AXSelectedText insertion (works for most text fields)
        err, sel_range = AXCopy(focused, "AXSelectedTextRange", None)
        _dbg(f"AX: AXSelectedTextRange err={err}, has_range={sel_range is not None}")
        if err == 0 and sel_range is not None:
            # Snapshot the field first: an insert that changes nothing at all
            # is the signature of the Chromium lie, even when the same words
            # happen to be sitting at the caret already.
            before = _read_back_near_caret(focused, len(text))
            err = AXSet(focused, "AXSelectedText", text)
            _dbg(f"AX: AXSelectedText set err={err}")
            if err == 0 or err is None:
                # err == 0 is not proof. Chromium-family apps (Chrome, Slack,
                # Teams, Dia, WhatsApp) report success and insert nothing, so
                # the dictation vanished — with preserve_clipboard on there was
                # no second attempt. Read it back before believing them.
                verdict = _poll_verify(
                    text,
                    lambda: _read_back_near_caret(focused, len(text)),
                    before,
                )
                _dbg(f"AX: AXSelectedText read-back {verdict} in {app_name}")
                if verdict != "missing":
                    # "unknown" (nothing readable) is trusted: an element that
                    # accepts the write but exposes no text at all was never
                    # observed, and treating it as a failure would double-paste
                    # every dictation there.
                    _dbg(f"AX: insertion OK via AXSelectedText in {app_name}")
                    return True
                # Do NOT try AXValue after a missing verdict: that path appends
                # at the end of the document, so a false negative would both
                # duplicate the text and put the copy in the wrong place. Cmd+V
                # inserts at the caret and is the safe fallback.
                _dbg(f"AX: AXSelectedText lied (err=0, nothing inserted) in {app_name}")
                if bundle_id:
                    _AX_INSERT_BROKEN.add(bundle_id)
                return False

        # Try setting AXValue directly as alternative (some fields support this)
        err, current_val = AXCopy(focused, "AXValue", None)
        _dbg(f"AX: AXValue read err={err}, has_val={current_val is not None}")
        if err == 0 and current_val is not None:
            new_val = str(current_val) + text
            err = AXSet(focused, "AXValue", new_val)
            _dbg(f"AX: AXValue set err={err}")
            if err == 0 or err is None:
                # Same lie is possible here. Verify against the whole value,
                # not a caret window: this path appends at the end, which the
                # caret window would not cover. current_val is the before-shot.
                verdict = _poll_verify(
                    text, lambda: _read_ax_value(focused), str(current_val)
                )
                _dbg(f"AX: AXValue read-back {verdict} in {app_name}")
                if verdict != "missing":
                    _dbg(f"AX: insertion OK via AXValue in {app_name}")
                    return True
                _dbg(f"AX: AXValue set reported success but text is absent in {app_name}")
                if bundle_id:
                    _AX_INSERT_BROKEN.add(bundle_id)
                return False

        _dbg(f"AX: all methods failed for {app_name} (role={role_str})")
        return False

    except Exception as e:
        logger.debug("AX insertion exception: %s", e)
        return False


def _simulate_cmd_v():
    """Simulate Cmd+V keystroke via CGEvent (hardware-level tap).

    The trust state is logged next to the post because it is the only evidence
    the log can carry about whether this keystroke existed: posting to
    kCGHIDEventTap from an untrusted process is a silent no-op, so a line
    saying "Cmd+V sent" means nothing on its own. Callers check trust before
    getting here; this line is what makes a stale debug.log diagnosable.
    """
    from Quartz import (
        CGEventCreateKeyboardEvent,
        CGEventPost,
        CGEventSetFlags,
        kCGHIDEventTap,
        kCGEventFlagMaskCommand,
    )

    trusted = ax_trusted()
    logger.debug("Sending Cmd+V via kCGHIDEventTap (ax_trusted=%s)", trusted)
    _dbg(f"posting Cmd+V to kCGHIDEventTap (ax_trusted={trusted})")

    down = CGEventCreateKeyboardEvent(None, 0x09, True)
    CGEventSetFlags(down, kCGEventFlagMaskCommand)
    CGEventPost(kCGHIDEventTap, down)

    time.sleep(0.05)

    up = CGEventCreateKeyboardEvent(None, 0x09, False)
    CGEventSetFlags(up, kCGEventFlagMaskCommand)
    CGEventPost(kCGHIDEventTap, up)


# Where the last successful paste landed, for auto-learning. Module state
# rather than a return value on purpose: paste_text's three-way status string is
# consumed in several places, and widening it to a tuple would touch all of
# them for something only one caller cares about.
_last_capture = None


def get_last_capture():
    """The AXCapture for the most recent successful paste, or None.

    None means "do not watch this one": the paste failed, the target was a
    password field, the Google Docs canvas, or an Electron app whose AX tree
    did not exist yet. Cleared at the start of every paste, so it can never
    describe an older dictation than the one that just happened.
    """
    return _last_capture


def _record_capture(text: str, target_app) -> None:
    """Note where `text` landed so the auto-learn watcher can re-read it.

    Best-effort by construction: a capture that fails costs one dictation's
    worth of learning and must never cost the paste itself.
    """
    global _last_capture
    try:
        from keysay.autolearn.ax import capture

        _last_capture = capture(target_app, text)
        if _last_capture is not None:
            _dbg(f"autolearn: capture at caret {_last_capture.caret_range[0]}")
    except Exception as exc:
        _last_capture = None
        logger.debug("autolearn capture failed: %s", exc)


def _restore_clipboard_later(saved: str | None, delay: float = 1.5) -> None:
    """Put the previous clipboard back once the paste has landed.

    The delay matters: restoring immediately races the target app's own read of
    the pasteboard, and the user gets their old clipboard pasted instead.
    """
    import threading

    def _restore():
        time.sleep(delay)
        try:
            if saved is not None:
                _copy_to_clipboard(saved)
                _dbg(f"clipboard restored ({len(saved)} chars)")
            else:
                _dbg("nothing to restore — clipboard was empty")
        except Exception as exc:
            _dbg(f"clipboard restore failed: {exc}")

    threading.Thread(target=_restore, daemon=True, name="clip-restore").start()


def paste_text(
    text: str,
    clipboard_fallback: bool = True,
    preserve_clipboard: bool = False,
    target_app=None,
) -> str:
    """Insert text at the current cursor position.

    Args:
        text: Text to insert.
        clipboard_fallback: If True, fall back to Cmd+V when AX fails.
        preserve_clipboard: If True, don't touch the system clipboard.
            The text is inserted via AX only. If AX fails, the text is
            stored internally and the user can paste with Fn+V.
        target_app: NSRunningApplication captured at hotkey press time.

    Returns:
        "pasted"        — text was inserted (AX or Cmd+V)
        "clipboard"     — text copied to clipboard only (preserve mode)
        "no_permission" — nothing was inserted because this process is not
                          trusted for Accessibility. The text IS on the
                          clipboard so the user can press Cmd+V themselves.
        "failed"        — nothing worked
    """
    global _last_capture
    _last_capture = None

    if not text:
        return "failed"

    app_name = target_app.localizedName() if target_app else "none"
    _dbg(f"activating target: {app_name}")
    _activate_app(target_app)

    if not ax_trusted():
        # Covers both branches below, because without trust neither can insert:
        # an AX write into another process's element fails outright, and the
        # synthetic Cmd+V is dropped by the window server with no error. The
        # clipboard is the one channel that needs no permission, so the
        # dictation goes there and the status says what really happened.
        #
        # preserve_clipboard loses here on purpose. Its alternative is the
        # internal buffer, which is reached with Fn+V — and Fn+V pastes through
        # the same dropped Cmd+V, so preserving the clipboard would mean
        # discarding the dictation to protect a copied URL.
        _copy_to_clipboard(text)

        if clipboard_fallback and not preserve_clipboard:
            # Post the keystroke anyway. That is the whole premise of this
            # check: from an untrusted process the post to kCGHIDEventTap is a
            # silent no-op, so attempting costs nothing — while NOT attempting
            # would downgrade a working paste to a manual Cmd+V the moment
            # AXIsProcessTrusted() disagrees with what the window server
            # actually honours (stale TCC attribution, or the responsible
            # process owning the grant when keysay runs from source).
            #
            # The status stays "no_permission" either way. We never had
            # evidence the keystroke landed — that is precisely the bug — so
            # the honest answer does not depend on whether we posted it.
            #
            # The reasoning does not carry to the other configs: in preserve
            # mode attempting means clobbering the clipboard and scheduling a
            # restore that would wipe the dictation 1.5 s later, and with
            # clipboard_fallback off no keystroke is posted even when trusted.
            time.sleep(0.05)
            _simulate_cmd_v()
            _dbg(f"NOT Accessibility-trusted — Cmd+V posted into {app_name} "
                 f"anyway (a dropped post is free), but nothing confirms it "
                 f"landed; {len(text)} chars left on the clipboard")
        else:
            _dbg(f"NOT Accessibility-trusted — no paste attempted into "
                 f"{app_name}; {len(text)} chars left on the clipboard for a "
                 f"manual Cmd+V")
        return "no_permission"

    if preserve_clipboard:
        # Try AX insertion first — it never touches the clipboard at all.
        _dbg("preserve_clipboard: trying AX insertion")
        if _insert_via_accessibility(text, target_app):
            _dbg("AX insertion succeeded")
            _record_capture(text, target_app)
            return "pasted"

        # AX fails wherever there is no real text field to target: Google Docs
        # and similar canvas-rendered editors expose no AXTextArea, so the
        # insertion silently does nothing. Previously this gave up here and the
        # text was never pasted. "Preserve clipboard" means restore it
        # afterwards, not refuse to use it — so fall back to Cmd+V and put the
        # old contents back.
        if clipboard_fallback:
            saved = _get_clipboard()
            _dbg(f"AX failed — Cmd+V fallback, saved clipboard ({len(saved or '')} chars)")
            _copy_to_clipboard(text)
            time.sleep(0.05)
            _simulate_cmd_v()
            _restore_clipboard_later(saved)
            # The caret read here can still be the pre-paste one in a Chromium
            # app, which the capture's read window is sized to tolerate. Waiting
            # for it to settle would block the main thread for no benefit.
            _record_capture(text, target_app)
            return "pasted"

        _dbg("AX failed and no clipboard fallback — text stored for Fn+V")
        return "clipboard"  # caller shows "Fn+V to paste"

    # Normal flow: put on clipboard + Cmd+V
    _copy_to_clipboard(text)

    if clipboard_fallback:
        _dbg(f"pasting via Cmd+V into {app_name}")
        time.sleep(0.05)
        _simulate_cmd_v()
        _dbg("Cmd+V sent")
        _record_capture(text, target_app)
        return "pasted"

    return "clipboard"


def paste_from_buffer(text: str, target_app=None) -> str:
    """Paste stored text via Fn+V — briefly uses clipboard then restores.

    Called when user presses Fn+V to paste from keysay's internal buffer.
    Saves clipboard, pastes, restores after a delay.

    Returns the same statuses as paste_text.
    """
    if not text:
        return "failed"

    _activate_app(target_app)

    if not ax_trusted():
        # Same silent drop as paste_text, with one extra way to lose the text:
        # the restore below would wipe the clipboard 1.5 s later, which is the
        # only copy left once the keystroke goes nowhere. Leave it there.
        _copy_to_clipboard(text)
        _dbg("Fn+V: NOT Accessibility-trusted — text left on the clipboard, "
             "no restore scheduled")
        return "no_permission"

    saved = _get_clipboard()
    _dbg(f"Fn+V: saved clipboard ({len(saved or '')} chars)")

    _copy_to_clipboard(text)
    time.sleep(0.05)
    _simulate_cmd_v()
    _dbg("Fn+V: Cmd+V sent")

    # Restore after generous delay
    import threading

    def _restore():
        time.sleep(1.5)
        if saved is not None:
            _copy_to_clipboard(saved)
        _dbg("Fn+V: clipboard restored")

    threading.Thread(target=_restore, daemon=True).start()
    return "pasted"
