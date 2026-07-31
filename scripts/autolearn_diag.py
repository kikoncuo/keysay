#!/usr/bin/env python3
"""Watch a text field the way auto-learn does, and print every step.

Why this exists: auto-learn never produced a journal line in Slack, and the
packaged app could not tell us why — the watcher reported through logger.debug,
which a GUI launch discards. That is fixed (see keysay/autolearn/diag.py), but
reading it back still costs a rebuild and a dictation. This script runs the SAME
code against a running app from a terminal, with no build and no dictation, so
the question "does Slack's Accessibility tree even reflect the user's edit?" can
be answered in twenty seconds.

Usage:

    python3 scripts/autolearn_diag.py                 # Slack, 20 s
    python3 scripts/autolearn_diag.py --app Notes
    python3 scripts/autolearn_diag.py --app Slack --seconds 40 --interval 0.5

What it does, in the order the app does it:

  1. waits while you click into the field you want watched (--focus-delay),
  2. sets AXManualAccessibility and waits out the Chromium warm-up,
  3. reads ONE dictation's worth of text around the caret (--pasted-len, the
     length of a typical dictation) — that reading stands in for "the text
     keysay just pasted", so the read window is sized exactly as it would be
     after a real dictation,
  4. runs keysay.autolearn.ax.capture() with the real gates,
  5. polls the bounded window once per interval while you edit the text,
     printing what the reader returned, whether it changed, and which of the
     learner's gates rejected the edit.

Differences from the app, all deliberate:

  - it does not stop at the first learnable edit or the first failed read; it
    marks what the app WOULD have done and keeps polling to the ceiling, since
    a diagnostic that stops at the first surprise hides the second one,
  - its "not-in-pasted" gate is an APPROXIMATION. The app filters candidate
    rules against the words the ASR produced; here there is no dictation, so
    the stand-in is the text already in the field. An edit this script counts
    as learnable can therefore still be dropped by the real app,
  - it prints. Nothing here is written to disk.

Privacy: lengths, booleans, counts and gate names only — the same contract as
keysay/autolearn/diag.py. The field's text is held in memory for the run and
never printed, and neither are derived rule pairs: the journal may record those
because they come from words keysay itself pasted, whereas every word this
script could print comes out of the user's own document.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay.autolearn import ax as axmod
from keysay.autolearn.diag import set_sink
from keysay.autolearn.learner import derive_rules_explained
from keysay.autolearn.watcher import CEILING_S, POLL_INTERVAL_S, rules_from_pasted

# Chromium builds no usable AX tree until AXManualAccessibility is set, and then
# needs about this long to finish building it. The app cannot afford the wait on
# the paste path; a diagnostic can.
WARMUP_S = 3.0

# Stand-in length for "what keysay just pasted". It has to be a DICTATION's
# length, not the field's: ax.window_bounds reads pasted_len + 2 * READ_MARGIN
# characters, so passing the whole field here would make this script read far
# more of the user's document than the app ever does. 80 characters is a
# sentence of dictated speech.
PASTED_LEN = 80


def _trusted() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
    except ImportError:
        from Quartz import AXIsProcessTrusted
    return bool(AXIsProcessTrusted())


def _find_app(name: str):
    from AppKit import NSWorkspace

    wanted = name.casefold()
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        local = app.localizedName()
        if local and local.casefold() == wanted:
            return app
    return None


def _focused_element(app):
    AXCreate = axmod._ax()[0]
    ax_app = AXCreate(app.processIdentifier())
    err, element = axmod._get(ax_app, "AXFocusedUIElement")
    return ax_app, (element if err == 0 else None), err


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="autolearn_diag",
        description="Trace what the auto-learn watcher sees in a running app.",
    )
    parser.add_argument("--app", default="Slack", help="App name (default: Slack)")
    parser.add_argument(
        "--seconds", type=float, default=CEILING_S,
        help=f"How long to watch (default: {CEILING_S:.0f}, the app's ceiling)",
    )
    parser.add_argument(
        "--interval", type=float, default=POLL_INTERVAL_S,
        help=f"Seconds between polls (default: {POLL_INTERVAL_S:.1f})",
    )
    parser.add_argument(
        "--focus-delay", type=float, default=6.0,
        help="Seconds to click into the field before the capture (default: 6)",
    )
    parser.add_argument(
        "--warmup", type=float, default=WARMUP_S,
        help=f"Chromium AX warm-up wait (default: {WARMUP_S:.0f})",
    )
    parser.add_argument(
        "--pasted-len", type=int, default=PASTED_LEN,
        help=f"Dictation length to size the read window with "
             f"(default: {PASTED_LEN}). Bounds how much of the field is read.",
    )
    args = parser.parse_args()

    # The instrumentation the app writes to debug.log goes to the terminal here,
    # so what you read is literally what the app would have logged.
    set_sink(lambda line: print(f"    {line}"))

    if not _trusted():
        print("This process is NOT trusted for Accessibility, so every read "
              "below will fail.\nAdd your terminal in System Settings > "
              "Privacy & Security > Accessibility and run it again.")
        return 2

    app = _find_app(args.app)
    if app is None:
        print(f"{args.app} is not running.")
        return 2
    print(f"target: {args.app} (pid {app.processIdentifier()})")

    print(f"\nClick into the text field you want watched. Capturing in "
          f"{args.focus_delay:.0f}s...")
    time.sleep(args.focus_delay)

    ax_app, element, err = _focused_element(app)
    if element is None:
        print(f"no focused element in {args.app} (err={err}) — is a text field "
              f"focused, and is {args.app} frontmost?")
        return 1

    axmod._enable_manual_accessibility(ax_app)
    print(f"AXManualAccessibility set; waiting {args.warmup:.0f}s for the tree")
    time.sleep(args.warmup)

    ax_app, element, err = _focused_element(app)
    if element is None:
        print(f"focused element vanished during the warm-up (err={err})")
        return 1

    role = axmod._str_attr(element, "AXRole")
    n_chars = axmod._int_attr(element, "AXNumberOfCharacters")
    caret = axmod.caret_location(element)
    print(f"focused: role={role} nchars={n_chars} caret={caret}")

    if caret is None:
        print("no caret: capture() would stop here (nothing to anchor a read on)")
        return 1

    # Stand-in for "the text keysay just pasted": one dictation's worth of the
    # text around the caret. Sizing this off AXNumberOfCharacters instead would
    # make window_bounds ask for the WHOLE field plus 400 characters, i.e. this
    # diagnostic would read far more of the user's document than the app it is
    # diagnosing ever does.
    pasted_len = max(1, args.pasted_len)
    probe = axmod.AXCapture(
        element=element, caret_range=caret, pasted_text="x" * pasted_len,
        bundle_id=app.bundleIdentifier(), app_name=args.app,
    )
    pasted = axmod.read_window(probe)
    if not pasted:
        print(f"the field reads as {'unreadable' if pasted is None else 'empty'} "
              f"— type something into it first, then run this again")
        return 1
    print(f"read {len(pasted)} chars around the caret; the rule filter will "
          f"stand in for a {pasted_len}-char dictation\n")

    print("running the real capture gates:")
    capture = axmod.capture(app, probe.pasted_text)
    if capture is None:
        print("\ncapture declined (reason above). The app would not watch this "
              "field.")
        return 1

    start, length = axmod.window_bounds(capture.caret_range[0], pasted_len)
    print(f"\nwatching for {args.seconds:.0f}s, window=({start},{length}). "
          f"EDIT THE TEXT NOW — fix a word the way you would after a dictation.\n")

    reader = axmod.make_reader(capture)
    deadline = time.monotonic() + args.seconds
    baseline = None
    polls = 0
    would_have_stopped = None
    fired = None

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(args.interval, remaining))
        polls += 1
        current = reader()
        if current is None:
            note = "" if would_have_stopped else "   <-- the app would stop here"
            would_have_stopped = would_have_stopped or f"poll {polls}: unreadable"
            print(f"poll {polls:>2}: read=None{note}")
            continue
        if not current:
            # Same as the watcher: "" is "readable, our paste is not there
            # yet", and it must not become the baseline or the paste itself
            # would read as an edit on the next poll.
            print(f"poll {polls:>2}: read=empty (waiting for the paste)")
            continue
        if baseline is None:
            baseline = current
            print(f"poll {polls:>2}: read=ok len={len(current)} (baseline)")
            continue
        if current == baseline:
            print(f"poll {polls:>2}: read=ok len={len(current)} changed=False")
            continue

        derived, gate = derive_rules_explained(baseline, current)
        rules = rules_from_pasted(derived, pasted)
        if derived and not rules:
            gate = "not-in-pasted"
        note = ""
        if rules and not fired:
            fired = rules
            note = "   <-- the app would offer this on the pill and stop"
        # Counts and gate names only, never the pairs themselves: unlike the
        # journal's rules, every word in these came out of the user's own text.
        print(f"poll {polls:>2}: read=ok len={len(current)} changed=True "
              f"baseline_len={len(baseline)} derive={gate} "
              f"rules={len(rules)}{note}")

    print(f"\n{polls} polls in {args.seconds:.0f}s.")
    if fired:
        print(f"VERDICT: an edit was seen and turned into {len(fired)} rule(s). "
              f"Auto-learn works against this field. (The rules themselves are "
              f"not printed — see the privacy note at the top; the app filters "
              f"them against the dictation, this script cannot.)")
    elif would_have_stopped:
        print(f"VERDICT: the read failed ({would_have_stopped}). The app stops "
              f"watching at the first failed read, so nothing could be learned "
              f"here.")
    elif baseline is None:
        print("VERDICT: no reading ever succeeded — the window is unreadable in "
              "this app.")
    else:
        print("VERDICT: reads worked and no change was ever derived. Either the "
              "edit never reached the Accessibility tree, or every gate above "
              "rejected it — the derive= names say which.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
