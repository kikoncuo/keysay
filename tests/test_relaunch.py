"""Tests for keysay/relaunch.py — coming back after a permission change.

The old relaunch was `open -n`, which forces a brand new instance, fired from
an atexit hook armed by ANY SIGTERM. That is how two keysay processes ended up
alive at once, each with a hotkey listener, pasting every dictation twice.

Two properties are locked down here: the command never contains -n and never
launches before the old process is gone, and the relaunch only fires for
something that genuinely looks like a TCC restart. There are two discriminators
for that second part, because the first one alone missed the commonest case —
an app with every permission already granted never shows the dialog that arms
it, and that is exactly the app the user removes and re-adds in System
Settings.

Runs under the offscreen QPA — one test builds the real PermissionsDialog,
which is where the arming happens.

Run: python3 tests/test_relaunch.py
"""

import os
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay import relaunch
from keysay.relaunch import expect_reopen, relaunch_command, reopen_expected


def _dead_pid() -> int:
    """A pid guaranteed not to be running: spawn one and reap it."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


class _Spawn:
    """Stands in for subprocess.Popen so no test ever reopens the real app."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        return self

    @property
    def command(self) -> str:
        return self.calls[-1][0][-1]


def _with_fake_spawn(fn):
    real = relaunch.subprocess.Popen
    spawn = _Spawn()
    relaunch.subprocess.Popen = spawn
    try:
        return fn(spawn)
    finally:
        relaunch.subprocess.Popen = real


# --- the command shape -----------------------------------------------------

def test_the_command_never_forces_a_new_instance():
    # The whole bug in one assertion.
    cmd = relaunch_command(4242, "/Applications/keysay.app")
    assert " -n " not in cmd and not cmd.endswith(" -n")
    assert cmd.endswith("open /Applications/keysay.app")


def test_the_launch_comes_after_the_wait():
    # Plain `open` while we are still registered only reactivates the process
    # that is quitting, so the order is load-bearing, not cosmetic.
    cmd = relaunch_command(4242, "/Applications/keysay.app")
    assert cmd.index("kill -0 4242") < cmd.index("open ")


def test_a_path_with_spaces_survives_the_shell():
    cmd = relaunch_command(1, "/Users/me/My Apps/keysay.app")
    assert "'/Users/me/My Apps/keysay.app'" in cmd


def test_without_a_bundle_it_re_execs_the_module():
    cmd = relaunch_command(1, None, python_exe="/opt/py/bin/python3")
    assert cmd.endswith("/opt/py/bin/python3 -m keysay")


def test_the_wait_is_bounded():
    # A process that never exits must not leave a shell spinning forever.
    cmd = relaunch_command(1)
    assert f"-lt {relaunch._WAIT_TICKS}" in cmd


# --- the command actually run ----------------------------------------------

def test_a_dead_pid_is_not_waited_for():
    # /bin/echo instead of `open`: same command shape, nothing launched.
    cmd = relaunch_command(_dead_pid(), None, python_exe="/bin/echo")
    started = time.time()
    out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True,
                         timeout=30)
    assert out.stdout.strip() == "-m keysay"
    assert time.time() - started < 2.0


def test_a_living_pid_is_waited_for():
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.8)"])
    cmd = relaunch_command(holder.pid, None, python_exe="/bin/echo")
    started = time.time()
    out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True,
                         timeout=30)
    elapsed = time.time() - started
    holder.wait(timeout=10)
    assert out.stdout.strip() == "-m keysay"
    assert elapsed >= 0.5, f"relaunched after {elapsed:.2f}s, before the app was gone"


# --- when it spawns at all -------------------------------------------------

def test_running_from_source_does_not_reopen_by_default():
    # `kill` is how development stops a source run; it has to stay stopped.
    def check(spawn):
        assert relaunch.bundle_path() is None, "the test suite is not a bundle"
        assert relaunch.reopen_after_exit() is False
        assert spawn.calls == []

    _with_fake_spawn(check)


def test_the_dialog_button_reopens_a_source_run():
    def check(spawn):
        assert relaunch.reopen_after_exit(source_fallback=True) is True
        assert spawn.command.endswith("-m keysay")
        assert spawn.calls[-1][1]["start_new_session"] is True

    _with_fake_spawn(check)


def test_the_spawned_command_waits_for_this_process():
    def check(spawn):
        relaunch.reopen_after_exit(source_fallback=True)
        assert f"kill -0 {os.getpid()}" in spawn.command

    _with_fake_spawn(check)


# --- arming ----------------------------------------------------------------

def test_nothing_is_armed_by_default():
    relaunch._reopen_expected = False
    assert reopen_expected() is False


def test_arming_sticks():
    relaunch._reopen_expected = False
    expect_reopen("test")
    assert reopen_expected() is True


def test_a_grant_that_changed_under_us_arms_the_relaunch_with_no_dialog():
    """The hole the dialog-only discriminator left, and the regression it was.

    A fully-permitted keysay never builds the permissions dialog (check_and_prompt
    returns early when nothing is missing), so nothing was ever armed — and that
    is the steady state, every run after the first. The user then performs the
    documented ritual (System Settings > Accessibility, remove with (–), add
    with (+)), macOS SIGTERMs the app for the TCC change, and it stayed dead.
    """
    relaunch._reopen_expected = False
    relaunch.note_accessibility(True)
    assert relaunch.accessibility_changed(lambda: False) is True


def test_regaining_a_grant_counts_as_a_change_too():
    # The other half of the same ritual: re-adding kills the app a second time.
    relaunch.note_accessibility(False)
    assert relaunch.accessibility_changed(lambda: True) is True


def test_an_unchanged_grant_is_not_a_reason_to_come_back():
    # This is what keeps a plain `kill` from resurrecting an app that never
    # showed the dialog: nothing about the permissions moved.
    relaunch.note_accessibility(True)
    assert relaunch.accessibility_changed(lambda: True) is False


def test_no_snapshot_makes_no_claim():
    relaunch._accessibility_at_start = None
    assert relaunch.accessibility_changed(lambda: True) is False


def test_a_trust_read_that_fails_is_not_read_as_a_change():
    # The exit hook must not resurrect the app because the AX API refused to
    # answer while the process was on its way out.
    relaunch.note_accessibility(True)

    def broken():
        raise OSError("AX API unavailable")

    assert relaunch.accessibility_changed(broken) is False


def test_a_fully_permitted_startup_still_records_the_baseline():
    """check_and_prompt is the only place that already reads the grant.

    Without the snapshot taken there, accessibility_changed can never answer
    anything but False and the regression above comes straight back.
    """
    from keysay.ui import permissions_dialog as pd

    real = (pd.check_accessibility, pd.check_microphone, pd.check_screen_recording)
    pd.check_accessibility = lambda: True
    pd.check_microphone = lambda: True
    pd.check_screen_recording = lambda: True
    relaunch._accessibility_at_start = None
    try:
        assert pd.check_and_prompt() is True, "nothing missing: no dialog"
        assert relaunch._accessibility_at_start is True
        assert relaunch.accessibility_changed(lambda: False) is True
    finally:
        (pd.check_accessibility, pd.check_microphone,
         pd.check_screen_recording) = real


def test_showing_the_permissions_dialog_arms_the_relaunch():
    # This is the discriminator that replaces "any SIGTERM": macOS only kills
    # us for a permission change, and keysay always shows this dialog when a
    # permission is in question.
    from PyQt6.QtWidgets import QApplication

    from keysay.ui.permissions_dialog import PermissionsDialog

    app = QApplication.instance() or QApplication([])
    relaunch._reopen_expected = False
    dialog = PermissionsDialog(["accessibility"], bundled=True)
    try:
        assert reopen_expected() is True
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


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
