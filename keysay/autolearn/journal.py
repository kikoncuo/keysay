"""Append-only log of what auto-learning decided, and nothing else.

This exists so the feature can be dark-launched: rules are derived and recorded
but not yet applied, and the quality of the derivation is judged from real
usage rather than from the synthetic cases in tests/test_autolearn_learner.py.

What a line contains is a privacy decision, not an oversight:

    {"ts", "app", "rules", "decision"}

The app *name*, the derived word pairs, and the outcome. Never the pasted text,
never the surrounding document, never anything read from the field beyond the
one or two words that make up a rule. A rule pair is the smallest thing that
can still tell us whether the derivation was right.

JSONL, uncapped, and separate from history.json (which the UI rewrites whole on
every dictation) — these lines are the only evidence of how auto-learning
behaves in the wild, so nothing may rotate them away.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

# Duplicated from keysay.history rather than imported, so this package keeps
# importing nothing from the rest of keysay (see keysay/autolearn/__init__.py).
CONFIG_DIR = os.path.expanduser("~/Library/Application Support/keysay")
JOURNAL_PATH = os.path.join(CONFIG_DIR, "autolearn.jsonl")


def append_decision(
    app: str,
    rules: list,
    decision: str,
    path: str | None = None,
) -> None:
    """Append one decision line. Never raises — journalling is not worth a crash.

    `path` is a parameter so tests write to a temporary file instead of the
    user's real journal.
    """
    target = path or JOURNAL_PATH
    entry = {
        "ts": datetime.now().isoformat(),
        "app": app,
        "rules": [[str(find), str(replace)] for find, replace in rules],
        "decision": decision,
    }
    try:
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(target, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.debug("autolearn journal write failed: %s", exc)


def read_journal(path: str | None = None) -> list[dict]:
    """Read the journal back, skipping any line that is not valid JSON.

    Only used by tests and by hand while evaluating the dark launch; the app
    never reads what it wrote.
    """
    target = path or JOURNAL_PATH
    if not os.path.exists(target):
        return []
    entries = []
    with open(target) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries
