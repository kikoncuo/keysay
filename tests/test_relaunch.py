"""Tests for keysay/relaunch.py — coming back after a permission change.

The old relaunch was `open -n`, which forces a brand new instance, fired from
an atexit hook armed by ANY SIGTERM. That is how two keysay processes ended up
alive at once, each with a hotkey listener, pasting every dictation twice.

Two properties are locked down here: the command never contains -n and never
launches before the old process is gone, and the arming flag is only set by
something that genuinely precedes a TCC restart.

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
