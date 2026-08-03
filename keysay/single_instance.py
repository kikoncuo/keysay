"""One keysay per user account.

Two copies running at once is not cosmetic: each installs its own CGEvent
hotkey listener, so one press starts two recordings and one dictation is pasted
twice. That is what BUG A looked like in Slack — debug.log had every line
duplicated (two "PRESS", two "Target app", two "Cmd+V sent"), which is two
processes, not one process pasting twice.

The guard is an exclusive flock() on a file in the config directory that holds
the owner's pid as its content. Why this mechanism, for a PyInstaller .app:

* flock is owned by the KERNEL, so a crashed or SIGKILLed instance releases it
  instantly and the next launch just works. A pid file on its own has to be
  cleaned up by the dying process, and once the recorded pid is recycled by
  some unrelated program every future launch is refused — a permanently
  bricked startup, worse than the bug being fixed.
* it needs no process scan. The bundle's helper children run the SAME
  executable path, so `ps | grep keysay` counts several processes for a single
  instance and would refuse a legitimate launch. Those children never call
  acquire(), and they are all spawned through subprocess, i.e. fork+exec, so
  FD_CLOEXEC drops the descriptor at the exec and the lock dies with us.

The exec half of that matters and is not a detail. A child that inherits the
descriptor across a BARE fork shares our open file description, and an flock
lives on the description, not the process — so the lock stays held after we die
and the next launch is refused until that child exits. MEASURED: parent
acquires, forks, exits; the next acquire() is refused. That is the permanently
bricked startup this module exists to avoid, so nothing keysay runs may fork
without exec while holding this lock. Today nothing does: keysay/ contains no
os.fork, os.exec*, os.posix_spawn or multiprocessing, only subprocess, and the
bundle is PyInstaller onedir, whose bootloader does not fork. The dependencies
are not silent either — a packaged run spawns a multiprocessing.resource_tracker
(observed in a frozen build's stderr) — but that one re-execs the interpreter,
which is exactly the case FD_CLOEXEC covers.

The pid in the file is deliberately NOT the authority. It exists so a duplicate
launch can bring the live instance to the front instead of vanishing silently,
and so a human reading the file knows who to look at.

Stdlib only, no PyQt: this runs before anything else at startup and must not be
able to fail for a reason of its own.
"""

import errno
import fcntl
import logging
import os
import time

logger = logging.getLogger(__name__)

# Mirrors config.CONFIG_DIR. Duplicated the way history.py and journal.py
# duplicate it, so the guard imports nothing from the rest of the app.
CONFIG_DIR = os.path.expanduser("~/Library/Application Support/keysay")
LOCK_PATH = os.path.join(CONFIG_DIR, "instance.lock")


def _dbg(msg: str, lock_path: str = LOCK_PATH):
    """Append a line to debug.log next to the lock file.

    The packaged GUI app is not run with --verbose, so the logging FileHandler
    is never installed and logger calls go nowhere. debug.log is the channel
    that actually reaches disk. Keying the path off the lock file keeps tests
    (which pass a temp lock path) out of the user's real log.
    """
    try:
        path = os.path.join(os.path.dirname(lock_path), "debug.log")
        with open(path, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} [instance] {msg}\n")
            f.flush()
    except Exception:
        pass


def _pid_alive(pid: int) -> bool:
    """Does this pid exist? EPERM counts as alive — it means someone owns it."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_lock_pid(lock_path: str = LOCK_PATH) -> int | None:
    """The pid recorded in the lock file, or None if there isn't a usable one.

    Never raises: a missing, empty or garbled file is just "unknown owner".
    """
    try:
        with open(lock_path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


# How long a refused launch waits for the winner to record its pid. acquire()
# takes the flock and writes the pid as two separate steps, so a launch that
# loses the race in that gap reads whatever the file still holds — usually the
# pid of a PREVIOUS run, long dead. It costs twice: debug.log is the one channel
# a future double-paste report is read from, and activate_running_instance()
# gives up on a dead pid, so the user's double-click brings nothing forward.
# The gap is two syscalls wide; half a second is far more than it needs, and it
# is only ever paid by a process that is about to exit anyway.
_HOLDER_WAIT_S = 0.5
_HOLDER_POLL_S = 0.01


def wait_for_lock_pid(lock_path: str = LOCK_PATH,
                      timeout_s: float = _HOLDER_WAIT_S) -> int | None:
    """The pid of the LIVE instance holding the lock, or None if none appears.

    A dead pid in the file is treated as "not written yet" rather than as an
    answer: the only situation this is called in is one where somebody else
    definitely holds the lock, so a dead pid can only be a stale record.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        pid = read_lock_pid(lock_path)
        if pid is not None and pid != os.getpid() and _pid_alive(pid):
            return pid
        if time.monotonic() >= deadline:
            return None
        time.sleep(_HOLDER_POLL_S)


class InstanceLock:
    """A held single-instance lock.

    Holds its descriptor open for the life of the process — the lock IS the
    open descriptor. There is deliberately no __del__: a garbage collection of
    this handle must never hand the hotkey listener to a second copy of the
    app, so dropping the reference leaks the descriptor instead of unlocking.
    """

    def __init__(self, path: str, fd: int | None, locked: bool = True):
        self.path = path
        self.pid = os.getpid()
        self._fd: int | None = fd
        # False when flock() was unavailable and the pid record — or nothing at
        # all — is what we are running on.
        self.enforced_by_kernel = locked

    @property
    def held(self) -> bool:
        return self._fd is not None

    def release(self):
        """Drop the lock. Safe to call twice.

        The file itself is left in place on purpose: unlinking it races with an
        instance that has already opened the same inode, and both would then
        hold a "lock" on a file nobody can find. A leftover file naming a dead
        pid costs nothing — acquire() reclaims it.
        """
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def acquire(lock_path: str = LOCK_PATH) -> InstanceLock | None:
    """Take the single-instance lock, or return None if another instance has it.

    None means "a live keysay already owns the hotkey" — the caller must exit
    without starting a listener or a paste path. Any other failure (unwritable
    directory, filesystem without flock) resolves in favour of starting: a
    guard that keeps the app from launching at all would be a worse bug than
    the duplicate it prevents.
    """
    try:
        os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        _dbg(f"lock file unusable (errno {exc.errno}) — starting unguarded", lock_path)
        return InstanceLock(lock_path, None, locked=False)

    # FD_CLOEXEC: every child we exec (open, screencapture, the relaunch shell)
    # would otherwise inherit this descriptor and keep the lock held after we
    # die, which is precisely the permanently-bricked startup this guard must
    # never cause.
    try:
        fcntl.fcntl(fd, fcntl.F_SETFD,
                    fcntl.fcntl(fd, fcntl.F_GETFD) | fcntl.FD_CLOEXEC)
    except OSError:
        pass

    locked = True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            os.close(fd)
            holder = wait_for_lock_pid(lock_path)
            _dbg(f"duplicate launch refused — "
                 f"{'pid ' + str(holder) if holder else 'an unnamed instance'} "
                 f"holds the lock", lock_path)
            return None
        # flock is unsupported here (some network filesystems answer ENOTSUP).
        # Fall back to the recorded pid: weaker, because a recycled pid reads
        # as alive, but it is only reachable on a filesystem the config
        # directory is not normally on.
        holder = read_lock_pid(lock_path)
        if holder is not None and holder != os.getpid() and _pid_alive(holder):
            os.close(fd)
            return None
        locked = False

    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode())
    except OSError:
        pass  # The lock is the descriptor; the pid is only a courtesy.

    # Whoever reads debug.log after a double-paste report needs to know which
    # pid owns the hotkey, and that exactly one claimed it.
    _dbg(f"instance lock held by pid {os.getpid()} "
         f"(kernel-enforced={locked})", lock_path)
    return InstanceLock(lock_path, fd, locked=locked)


def activate_running_instance(lock_path: str = LOCK_PATH) -> bool:
    """Bring the instance that owns the lock to the front.

    A launch that exits silently reads as a broken app, so the user who
    double-clicked the icon should see the running copy come forward.

    Targets the recorded pid through NSRunningApplication rather than
    `open <bundle>`: activating a pid cannot start a process, so a duplicate
    launch can never bounce back into launching yet another copy.

    Waits out the flock/pid-write gap (see wait_for_lock_pid) rather than
    reading once: the pid on disk in that gap belongs to a previous run, and
    activating a dead pid is the silent launch this function exists to prevent.
    """
    pid = wait_for_lock_pid(lock_path)
    if pid is None:
        return False
    try:
        from AppKit import (
            NSApplicationActivateAllWindows,
            NSApplicationActivateIgnoringOtherApps,
            NSRunningApplication,
        )
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is None:
            return False
        return bool(app.activateWithOptions_(
            NSApplicationActivateAllWindows | NSApplicationActivateIgnoringOtherApps))
    except Exception as exc:
        logger.debug("Could not activate running instance %s: %s", pid, exc)
        return False
