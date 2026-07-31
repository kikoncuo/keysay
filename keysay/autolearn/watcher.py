"""Watch the text we pasted for a user edit, and turn that edit into rules.

One watcher per dictation, single-shot: it fires its callback at most once and
then stops. It polls at 1 Hz for at most 20 s — the AX read is 0.12 ms, so the
poll costs nothing measurable, and a push-based AXObserver would need a
CFRunLoop that only exists on the Qt main thread (which this must never touch).

Threading contract: this module runs OFF the Qt main thread and imports no
PyQt6. `on_rules` is a plain callback invoked from the watcher thread; app.py
hands it a lambda whose only body is a signal emit, which is the one Qt call
that is safe from another thread. Doing anything else to a widget from here
segfaulted the app during development.

Privacy contract: the watched text lives in this object's locals for at most
the watcher's lifetime and is never written anywhere. Only the derived rules
leave the thread.

The reader is injected rather than built here so the whole pipeline is testable
without the Accessibility API — and so a target that cannot be read is simply a
watcher that is never started. Its three answers are: text (compare it), ""
(readable but our paste has not appeared yet — poll again), None (stop, for
good). See ax.make_reader for why the empty case cannot be terminal.

Every poll and every way a watch can end is reported through autolearn.diag,
which app.py points at debug.log. Before that existed this loop reported
through logger.debug, which the packaged app discards, so a watch that never
fired left NO evidence: we could not tell a dead element from an unchanging
window from a rejected edit. Lengths, booleans and gate names only — the window
content is the user's document and never leaves this thread.

KNOWN LIMITATION, to be judged from the journal this phase produces: firing on
the first learnable change can catch a word mid-retype. If the user selects
"Luis" and types "Lluis", the poll may land on "Ll", and ("Luis", "Ll") clears
every gate in the learner (4 chars, not a stopword, similarity 0.5). Nothing is
saved yet, so the cost today is a wrong line in the journal — count them before
deciding whether the fix (require the text to be stable for one extra poll,
paid for with one more second of latency) is worth it.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from keysay.autolearn.diag import dbg
from keysay.autolearn.learner import _fold, _tokenize, derive_rules_explained

logger = logging.getLogger(__name__)

# The user has to notice the mistake, click into the word and retype it. Beyond
# 20 s an edit is much more likely to be ordinary writing than a correction of
# our paste, and holding the pasted text in memory any longer buys nothing.
CEILING_S = 20.0

# 1 Hz. Faster only shortens an already-short detection delay; slower risks the
# ceiling expiring between polls.
POLL_INTERVAL_S = 1.0


def rules_from_pasted(
    rules: list[tuple[str, str]], pasted: str
) -> list[tuple[str, str]]:
    """Keep only rules whose find-side is a word we actually pasted.

    The watcher compares whole read windows, which include up to 200 characters
    of the user's own surrounding text on each side. An edit the user makes to
    *their* text in that margin is none of our business and must not become a
    rule — we can only claim a mis-transcription for words the ASR produced.
    """
    pasted_words = {_fold(w) for w in _tokenize(pasted)}
    return [r for r in rules if _fold(r[0]) in pasted_words]


class EditWatcher(threading.Thread):
    """Poll a text window; on the first learnable edit, call back and stop."""

    def __init__(
        self,
        pasted_text: str,
        reader: Callable[[], str | None],
        on_rules: Callable[[list[tuple[str, str]]], None],
        poll_interval_s: float = POLL_INTERVAL_S,
        ceiling_s: float = CEILING_S,
    ):
        super().__init__(daemon=True, name="autolearn-watch")
        self._pasted = pasted_text
        self._reader = reader
        self._on_rules = on_rules
        self._poll_interval_s = poll_interval_s
        self._ceiling_s = ceiling_s
        self._cancel = threading.Event()
        self._fired = False

    @property
    def fired(self) -> bool:
        """True once the callback has been invoked (it never is twice)."""
        return self._fired

    def cancel(self) -> None:
        """Stop watching. Safe from any thread, safe to call twice."""
        self._cancel.set()

    def run(self) -> None:
        deadline = time.monotonic() + self._ceiling_s
        started = time.monotonic()
        polls = 0

        def _end(reason: str) -> None:
            """One line per watch, naming why it stopped.

            Without this the only observable outcome was a journal line, so a
            watch that ended for any of the other four reasons left no trace at
            all and the four were indistinguishable.
            """
            dbg(
                f"watch end: reason={reason} polls={polls} "
                f"elapsed={time.monotonic() - started:.1f}s"
            )

        dbg(
            f"watch start: pasted_len={len(self._pasted)} "
            f"ceiling={self._ceiling_s:.0f}s poll={self._poll_interval_s:.1f}s"
        )

        # The baseline is taken on the FIRST POLL, not at start: a Cmd+V into a
        # Chromium app is applied asynchronously (~0.6 s measured), so a
        # baseline read now could capture the field as it was *before* our
        # paste. Every later comparison would then see the paste itself as an
        # insertion and no edit could ever be derived.
        baseline = None

        while not self._cancel.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _end("ceiling")
                return
            if self._cancel.wait(min(self._poll_interval_s, remaining)):
                _end("cancelled")
                return

            current = self._reader()
            polls += 1
            if current is None:
                # Element died, app quit, or the text became unreadable. ax.py
                # has already said which on its way out.
                dbg(f"poll {polls}: read=None")
                _end("unreadable")
                return
            if not current:
                # "" is the reader saying "readable, but our paste is not there
                # yet" — a Chromium composer that has not applied the Cmd+V.
                # It must never become the baseline: every later poll would then
                # see the paste itself as an insertion and no edit could be
                # derived. Waiting costs one poll and buys the whole feature in
                # Slack; see ax.make_reader.
                dbg(f"poll {polls}: read=empty (waiting for the paste)")
                continue

            if baseline is None:
                baseline = current
                dbg(f"poll {polls}: baseline len={len(current)}")
                continue
            if current == baseline:
                dbg(f"poll {polls}: read=ok len={len(current)} changed=False")
                continue

            try:
                derived, gate = derive_rules_explained(baseline, current)
                rules = rules_from_pasted(derived, self._pasted)
            except Exception as exc:
                logger.debug("rule derivation failed: %s", exc)
                dbg(f"poll {polls}: derivation raised {type(exc).__name__}")
                _end("error")
                return

            # `gate` names which of the learner's gates rejected the edit;
            # "not-in-pasted" is this module's own gate (rules_from_pasted),
            # and it is the only one that can turn a derived rule into none.
            if derived and not rules:
                gate = "not-in-pasted"
            dbg(
                f"poll {polls}: read=ok len={len(current)} changed=True "
                f"baseline_len={len(baseline)} derive={gate} "
                f"rules={len(rules)}"
            )

            if rules:
                self._fired = True
                try:
                    self._on_rules(rules)
                except Exception as exc:
                    logger.debug("autolearn callback failed: %s", exc)
                _end("fired")
                return
            # Changed but nothing learnable (the user typed a new sentence, or
            # is mid-word). Keep the ORIGINAL baseline — it is the state right
            # after our paste, and the finished edit still has to be derived
            # from that, not from a half-typed intermediate state.

        _end("cancelled")
