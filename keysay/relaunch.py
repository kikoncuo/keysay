"""Reopening keysay after it quits — as the same app, never as a second copy.

macOS reads an app's TCC grants only at launch, so granting Accessibility to a
running keysay changes nothing until it restarts. Both restart paths (the
permissions dialog's "Quit & Reopen" button, and the SIGTERM macOS sends when
the user grants a permission to a running app) therefore have to bring keysay
back themselves. That part is not optional and has been fixed once already.

What they must not do is what they used to do: `open -n`. -n FORCES a brand new
instance. debug.log showed every line duplicated — two "PRESS", two "Target
app", two "Cmd+V sent" — because two processes were alive with a hotkey
listener each, and one dictation was pasted twice.

Two rules follow, and this module exists so both callers obey them:

* launch with plain `open`, which reactivates a registered instance instead of
  starting another one;
* wait for the OLD process to be gone first. Plain `open` while we are still
  registered would only reactivate the copy that is on its way out — that is
  what -n was working around — and the single-instance lock would turn an
  early replacement into no app at all.

Whether the SIGTERM path fires at all is decided by two discriminators kept
here: expect_reopen (a permissions dialog was shown) and accessibility_changed
(the grant is not what it was at startup). What they honestly buy, so nobody
reads more into them than is there:

* a plain `kill` of a source run never reopens anything — there is no bundle,
  and reopen_after_exit refuses without one;
* a plain `kill` of the packaged app stays dead only in a session that neither
  showed the dialog nor saw a grant change. Arming is permanent once set, and
  every rebuild changes the code signature, which makes AXIsProcessTrusted
  false, which shows the dialog — so in the session a developer works in
  straight after a build, `kill` DOES bring keysay back. `kill -9`, or Quit
  from the tray, is what stops it for good.

That resurrection is a nuisance, never BUG A: the reopen waits for this pid to
die and uses plain `open`, and single_instance.py refuses a second copy anyway.
Failing to come back after a real permission change is the expensive direction,
so both discriminators are ORed and both err towards firing.

Stdlib only, no PyQt: the atexit hook that calls this runs after Qt is gone.
"""

import logging
import os
import shlex
import subprocess
import sys
from typing import Callable

logger = logging.getLogger(__name__)

# 10 s ceiling on the wait. Quitting unloads up to three MLX models, which takes
# seconds; a process still alive after that is not going to exit at all, and
# then `open` merely reactivates it — no duplicate either way.
_WAIT_TICK_S = 0.1
_WAIT_TICKS = 100

_reopen_expected = False


def expect_reopen(reason: str) -> None:
    """Record that a system-initiated restart would be legitimate.

    A signal handler cannot see who sent SIGTERM — Darwin has no sigwaitinfo,
    so there is no si_pid — which is why the old handler treated `kill` and
    macOS's "Quit & Reopen" as the same event and resurrected the app whenever
    anyone killed it. This is the discriminator we *can* observe: keysay only
    gets terminated for a permission change when a permission was in question,
    and it always shows the permissions dialog in that case.
    """
    global _reopen_expected
    if not _reopen_expected:
        logger.info("Relaunch after termination armed: %s", reason)
    _reopen_expected = True


def reopen_expected() -> bool:
    """Has anything in this session made a TCC-driven restart plausible?"""
    return _reopen_expected


# Accessibility trust as it was at startup, or None when nobody recorded it.
_accessibility_at_start: bool | None = None


def note_accessibility(trusted: bool) -> None:
    """Snapshot the Accessibility grant at startup, for accessibility_changed."""
    global _accessibility_at_start
    _accessibility_at_start = bool(trusted)


def accessibility_changed(read_trusted: Callable[[], bool] | None = None) -> bool:
    """Did the Accessibility grant change while we were running?

    The second discriminator, and the one that covers the case expect_reopen
    cannot. expect_reopen is armed by the permissions dialog, which is only
    built when a permission was MISSING at startup — so in the steady state
    (everything already granted, no dialog, which is every run after the first)
    nothing was armed, and the user performing the documented ritual "remove
    keysay with (–) and add it again with (+)" got a SIGTERM from macOS and an
    app that stayed dead.

    This is observable instead of predicted: keysay is terminated for a TCC
    change, and a TCC change is exactly what this reads. AXIsProcessTrusted is
    live within a running process — the permissions dialog polls it once a
    second and its cards turn green as grants happen — so the value at exit is
    the current one, not the one we launched with.

    Only Accessibility is compared. The other two checks in permissions_dialog
    cannot be run from an exit hook at all: check_microphone opens an audio
    stream, and check_screen_recording asks the system for access when preflight
    fails, i.e. it can raise a prompt on an app that is quitting.

    Returns False when nothing was snapshotted, so a caller that never recorded
    a baseline makes no claim either way.
    """
    if _accessibility_at_start is None:
        return False
    try:
        if read_trusted is None:
            from keysay.paste.paster import ax_trusted

            # force=True: the cached value could be from before the change we
            # are trying to detect.
            def read_trusted():
                return ax_trusted(force=True)

        return bool(read_trusted()) != _accessibility_at_start
    except Exception as exc:
        logger.debug("Could not re-read Accessibility trust: %s", exc)
        return False


def bundle_path() -> str | None:
    """Path to the enclosing .app bundle, or None when running from source."""
    exe = os.path.realpath(sys.executable)
    marker = ".app/Contents/"
    idx = exe.find(marker)
    if idx <= 0:
        return None
    return exe[: idx + len(".app")]


def relaunch_command(pid: int, target: str | None = None,
                     python_exe: str | None = None) -> str:
    """The /bin/sh one-liner that reopens keysay once `pid` has exited.

    Pure string building so the shape of the command is testable: no -n, and
    nothing launches before the old process is gone.
    """
    if target:
        launch = f"open {shlex.quote(target)}"
    else:
        launch = f"{shlex.quote(python_exe or sys.executable)} -m keysay"
    return (
        f"n=0; while kill -0 {int(pid)} 2>/dev/null && [ $n -lt {_WAIT_TICKS} ]; "
        f"do n=$((n+1)); sleep {_WAIT_TICK_S}; done; {launch}"
    )


def reopen_after_exit(source_fallback: bool = False) -> bool:
    """Spawn a detached shell that reopens keysay once THIS process is gone.

    source_fallback re-runs `python -m keysay` when there is no bundle. The
    dialog button wants that (the developer pressed it on purpose); the SIGTERM
    path does not, because from source a plain `kill` is how development stops
    the app and it must stay stopped.
    """
    target = bundle_path()
    if target and not os.path.isdir(target):
        target = None
    if target is None and not source_fallback:
        return False
    try:
        # start_new_session so the shell survives a signal aimed at our process
        # group — the whole point is that it outlives us.
        subprocess.Popen(
            ["/bin/sh", "-c", relaunch_command(os.getpid(), target)],
            start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as exc:
        logger.error("Relaunch failed, staying quit: %s", exc)
        return False
