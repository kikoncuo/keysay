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

Privacy contract, which is stricter than the journal's: these lines land in a
file the user never sees and may be pasted into a bug report, so they carry
LENGTHS, BOOLEANS, COUNTS and GATE NAMES only. No window content, no document
text, ever. The one exception is a derived rule pair, which the journal already
records for the same reason: it is the smallest thing that can still say
whether the derivation was right.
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

# The watcher thread and the Qt main thread both write. The sink app.py hands
# us opens the file per call with no lock of its own, so serialise here — an
# interleaved diagnostic line is worse than no line, because it reads as a
# different fact.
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
