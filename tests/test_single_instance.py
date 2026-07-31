"""Tests for the single-instance guard in keysay/single_instance.py.

Two keysay processes each install a CGEvent hotkey listener, so one press
recorded twice and one dictation was pasted twice into Slack. The guard is an
flock on a file under the config directory; everything here exercises that lock
directly — no .app is ever launched.

Two macOS facts the tests lean on, both measured on this machine:
  * flock() is per open file description, so a SECOND os.open() of the same
    path conflicts even inside one process. That is what makes "another
    instance already holds it" testable without a second app.
  * the kernel releases an flock when the holding descriptor closes, including
    when the process dies for any reason. That is what makes a stale lock file
    from a crashed instance harmless.

Run: python3 tests/test_single_instance.py
"""

import fcntl
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keysay import single_instance
from keysay.single_instance import (
    InstanceLock,
    acquire,
    activate_running_instance,
    read_lock_pid,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_TMP = tempfile.mkdtemp(prefix="keysay-lock-test-")
_counter = [0]


def _lock_path() -> str:
    """A fresh lock path per test — one test must not inherit another's file."""
    _counter[0] += 1
    return os.path.join(_TMP, f"case{_counter[0]}", "instance.lock")


def _dead_pid() -> int:
    """A pid that is guaranteed not to be running: spawn one and reap it."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# --- acquiring -------------------------------------------------------------

def test_acquire_creates_the_lock_file_and_records_our_pid():
    path = _lock_path()
    lock = acquire(path)
    try:
        assert lock is not None
        assert lock.held
        assert lock.enforced_by_kernel, "flock must be doing the work locally"
        assert read_lock_pid(path) == os.getpid()
    finally:
        lock.release()


def test_missing_config_directory_is_created():
    path = os.path.join(_TMP, "does", "not", "exist", "instance.lock")
    lock = acquire(path)
    try:
        assert lock is not None
        assert os.path.exists(path)
    finally:
        lock.release()


# --- refusing a second instance --------------------------------------------

def test_second_acquire_is_refused_while_the_first_is_held():
    path = _lock_path()
    first = acquire(path)
    try:
        assert first is not None
        assert acquire(path) is None, "a second listener must never start"
    finally:
        first.release()


def test_a_refused_acquire_leaves_the_holder_untouched():
    # The loser must not rewrite the pid record, or the winner becomes
    # unfindable and the duplicate launch has nobody to bring to the front.
    path = _lock_path()
    first = acquire(path)
    try:
        assert acquire(path) is None
        assert read_lock_pid(path) == os.getpid() == first.pid
        assert first.held
    finally:
        first.release()


def test_a_live_second_process_is_refused_and_its_exit_frees_the_lock():
    # The real shape of the bug: a whole second process. It holds the lock
    # until its stdin closes, and the moment it exits the lock is available
    # again — that is "released on clean exit" across a process boundary.
    path = _lock_path()
    holder = subprocess.Popen(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {REPO!r});"
         f"from keysay.single_instance import acquire;"
         f"lock = acquire({path!r});"
         f"print('held' if lock else 'refused', flush=True);"
         f"sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert acquire(path) is None, "our launch must lose to the live one"
        assert read_lock_pid(path) == holder.pid
    finally:
        holder.stdin.close()
        holder.wait(timeout=10)

    reclaimed = acquire(path)
    try:
        assert reclaimed is not None, "a departed instance must free the hotkey"
    finally:
        reclaimed.release()


# --- stale locks must never brick startup ----------------------------------

def test_a_lock_file_naming_a_dead_pid_is_reclaimed():
    # What a crash or a SIGKILL leaves behind. The kernel already dropped the
    # flock, so the leftover file is only a name — it must not refuse anyone.
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{_dead_pid()}\n")

    lock = acquire(path)
    try:
        assert lock is not None
        assert read_lock_pid(path) == os.getpid(), "the record must be taken over"
    finally:
        lock.release()


def test_a_garbled_lock_file_is_reclaimed():
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("not a pid at all")

    assert read_lock_pid(path) is None
    lock = acquire(path)
    try:
        assert lock is not None
    finally:
        lock.release()


def test_an_empty_lock_file_is_reclaimed():
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()

    lock = acquire(path)
    try:
        assert lock is not None
    finally:
        lock.release()


def test_read_lock_pid_of_a_missing_file_is_none():
    assert read_lock_pid(os.path.join(_TMP, "never-written.lock")) is None


# --- releasing -------------------------------------------------------------

def test_release_lets_the_next_instance_in():
    path = _lock_path()
    first = acquire(path)
    first.release()
    assert not first.held

    second = acquire(path)
    try:
        assert second is not None
    finally:
        second.release()


def test_release_is_idempotent():
    path = _lock_path()
    lock = acquire(path)
    lock.release()
    lock.release()  # atexit can run alongside an explicit quit path.
    assert not lock.held


def test_the_lock_file_is_not_unlinked_on_release():
    # Unlinking races an instance that already opened the same inode: both
    # would then "hold" a lock on a file nobody else can find.
    path = _lock_path()
    lock = acquire(path)
    lock.release()
    assert os.path.exists(path)


def test_dropping_the_handle_does_not_release_the_lock():
    # There is no __del__ on purpose. If garbage collecting the handle
    # unlocked, a stray reference count would hand the hotkey to a second copy.
    import gc

    path = _lock_path()
    acquire(path)  # no reference kept
    gc.collect()
    assert acquire(path) is None, "GC must not be able to unlock the app"


# --- children of the running instance --------------------------------------

def test_a_helper_child_cannot_hold_the_lock_after_its_parent_dies():
    # A PyInstaller .app spawns helper children running the SAME executable.
    # If one inherited the lock descriptor it would keep the lock alive after
    # the app quit, and keysay would never start again. FD_CLOEXEC is what
    # stops that, so the child is spawned with close_fds off to prove it.
    path = _lock_path()
    holder = subprocess.run(
        [sys.executable, "-c",
         f"import subprocess, sys; sys.path.insert(0, {REPO!r});"
         f"from keysay.single_instance import acquire;"
         f"lock = acquire({path!r});"
         f"assert lock is not None;"
         f"child = subprocess.Popen(['/bin/sh', '-c', 'sleep 20'],"
         f" close_fds=False, stdin=subprocess.DEVNULL,"
         f" stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL);"
         f"print(child.pid, flush=True)"],
        capture_output=True, text=True, timeout=30)
    assert holder.returncode == 0, holder.stderr
    child_pid = int(holder.stdout.strip())

    try:
        lock = acquire(path)
        assert lock is not None, "a surviving helper child must not brick startup"
        lock.release()
    finally:
        try:
            os.kill(child_pid, 9)
        except OSError:
            pass


def test_the_lock_descriptor_is_closed_on_exec():
    """FD_CLOEXEC is the entire mechanism behind the test above.

    An flock lives on the open file description, not on the process, so a child
    that keeps the descriptor keeps the LOCK — startup bricked until it exits.
    exec drops it because of this flag; a bare fork would not, which is why the
    module docstring says nothing keysay runs may fork without exec while
    holding this lock.
    """
    path = _lock_path()
    lock = acquire(path)
    try:
        assert lock is not None and lock._fd is not None
        assert fcntl.fcntl(lock._fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
    finally:
        lock.release()


# --- naming the holder -----------------------------------------------------

def test_a_dead_pid_is_never_reported_as_the_holder():
    # acquire() takes the flock and writes its pid as two separate syscalls.
    # A launch refused in that gap reads whatever is still on disk — usually a
    # previous run's pid. Reporting it would send activate_running_instance()
    # after a process that no longer exists, i.e. a double-click that brings
    # nothing forward.
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{_dead_pid()}\n")
    assert single_instance.wait_for_lock_pid(path, timeout_s=0.05) is None


def test_the_holders_pid_is_waited_for_rather_than_read_once():
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{_dead_pid()}\n")  # the stale record the race exposes
    holder = subprocess.Popen(
        [sys.executable, "-c",
         f"import sys, time; sys.path.insert(0, {REPO!r});"
         f"time.sleep(0.2);"
         f"from keysay.single_instance import acquire;"
         f"lock = acquire({path!r});"
         f"assert lock is not None;"
         f"time.sleep(5)"])
    try:
        assert single_instance.wait_for_lock_pid(path, timeout_s=3.0) == holder.pid
    finally:
        holder.kill()
        holder.wait(timeout=10)


def test_a_refused_launch_names_the_live_holder_in_the_log():
    # debug.log is the channel the next double-paste report will be read from,
    # so the pid in it has to be the one that owns the hotkey.
    path = _lock_path()
    holder = subprocess.Popen(
        [sys.executable, "-c",
         f"import sys, time; sys.path.insert(0, {REPO!r});"
         f"from keysay.single_instance import acquire;"
         f"lock = acquire({path!r});"
         f"assert lock is not None;"
         f"print('ready', flush=True); time.sleep(5)"],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert acquire(path) is None
        with open(os.path.join(os.path.dirname(path), "debug.log")) as f:
            log = f.read()
        assert f"duplicate launch refused — pid {holder.pid} holds the lock" in log, log
    finally:
        holder.kill()
        holder.wait(timeout=10)


# --- pid liveness ----------------------------------------------------------

def test_pid_alive_says_yes_for_this_process():
    assert single_instance._pid_alive(os.getpid())


def test_pid_alive_says_no_for_a_reaped_process():
    assert not single_instance._pid_alive(_dead_pid())


def test_pid_alive_rejects_nonsense_pids():
    # pid 0 is "every process in our group" for kill(2) — never treat it as a
    # keysay instance.
    assert not single_instance._pid_alive(0)
    assert not single_instance._pid_alive(-1)


# --- bringing the running instance forward ---------------------------------

def test_activating_is_skipped_when_the_recorded_pid_is_dead():
    path = _lock_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{_dead_pid()}\n")
    assert activate_running_instance(path) is False


def test_activating_is_skipped_when_the_lock_names_us():
    # Activating ourselves would be a launch that only looked like it worked.
    path = _lock_path()
    lock = acquire(path)
    try:
        assert activate_running_instance(path) is False
    finally:
        lock.release()


def test_activating_is_skipped_when_there_is_no_lock_file():
    assert activate_running_instance(os.path.join(_TMP, "absent.lock")) is False


# --- the guard must stay importable before Qt exists -----------------------

def test_module_does_not_drag_in_pyqt():
    # It runs before the QApplication is built, and app startup is where the
    # duplicate has to be caught — importing Qt here would be a hard failure
    # in exactly the situation the guard is for.
    out = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {REPO!r});"
         f"import keysay.single_instance;"
         f"print('PyQt6' in sys.modules)"],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_the_lock_handle_reports_the_owning_pid():
    path = _lock_path()
    lock = acquire(path)
    try:
        assert isinstance(lock, InstanceLock)
        assert lock.pid == os.getpid()
        assert lock.path == path
    finally:
        lock.release()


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
