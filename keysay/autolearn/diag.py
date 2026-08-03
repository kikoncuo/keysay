"""The one channel autolearn's diagnostics are allowed to use.

Why this module exists at all: every other file in this package reported
through ``logger.debug``, and the packaged .app is never launched with
``--verbose``, so ``keysay/__main__.py`` never installs a logging FileHandler
and every one of those lines was discarded. The watcher ran blind — a whole
phase of real usage produced a journal that did not exist and no way to tell
which of six gates had rejected the edit.

app.py already owns a writer that does reach disk (``KeysayApp._dbg``, appending
to ``debug.log``). This module is the seam between the two: app.py calls
``set_sink(self._dbg)`` once at startup, and this package keeps importing
nothing from the rest of keysay and nothing from PyQt6 (see the package
docstring — the watcher thread calls into here, and touching Qt off the main
thread segfaulted the app).

Privacy contract for the lines THIS module emits, which is stricter than the
journal's: they carry LENGTHS, BOOLEANS, COUNTS and GATE NAMES only. No window
content, no document text, ever. The one exception is a derived rule pair,
which the journal already records for the same reason: it is the smallest thing
that can still say whether the derivation was right.

That contract covers the ``[autolearn]`` lines and nothing else. debug.log as a
whole is NOT safe to paste anywhere: app.py has written up to 80 characters of
each transcription to the same file since long before this module existed
(``TRANSCRIBE result``, ``PASTE: ... text=``). Anyone about to share the file
has to read it first — the guarantee here is that auto-learn adds nothing to
that problem, not that the problem is gone.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

# Written once at startup and read from the watcher thread. A plain module
# global rather than a class: there is exactly one sink per process, and giving
# it an owner would mean passing that owner down through ax.capture(), which is
# called from paster on the paste path.
_sink: Callable[[str], None] | None = None

# The watcher thread and the Qt main thread both call dbg(), and the sink
# app.py hands us opens the file per call with no lock of its own, so serialise
# the calls that come through HERE. It is not a guarantee about the file: the
# same sink is called directly from app.py, and paster.py and
# single_instance.py have writers of their own. What keeps those from tearing
# is that each line is one small write to a descriptor opened O_APPEND, not
# this lock.
_lock = threading.Lock()


def set_sink(sink: Callable[[str], None] | None) -> None:
    """Point autolearn's diagnostics at a writer that reaches disk.

    Passing None restores the default (drop everything), which is what tests
    and the diag script want when they take the sink over temporarily.
    """
    global _sink
    with _lock:
        _sink = sink


def get_sink() -> Callable[[str], None] | None:
    """The current sink, for a caller that wants to restore it afterwards."""
    return _sink


def dbg(msg: str) -> None:
    """Emit one diagnostic line. Never raises — this is instrumentation.

    Also goes to ``logger.debug`` so ``--verbose`` from source keeps working;
    the sink is what makes it survive in the packaged app.
    """
    logger.debug("%s", msg)
    sink = _sink
    if sink is None:
        return
    try:
        with _lock:
            sink(f"[autolearn] {msg}")
    except Exception:
        # A diagnostics channel that can take the app down is worse than one
        # that is silent.
        pass
