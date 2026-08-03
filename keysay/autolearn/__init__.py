"""Auto-learning: turn a user's edit of a pasted dictation into a rule.

Nothing in this package may import PyQt6. The watcher runs off the Qt main
thread and reports through plain callbacks; app.py owns the hop back onto the
main thread via a Qt signal. Touching a widget from the watcher thread
segfaulted the app once already.
"""

from .commit import commit_rule
from .diag import set_sink as set_diag_sink
from .learner import (
    apply_rules,
    classify_rule,
    derive_rules,
    derive_rules_explained,
    merge_rules,
    rule_kind,
)

__all__ = [
    "apply_rules",
    "classify_rule",
    "commit_rule",
    "derive_rules",
    "derive_rules_explained",
    "merge_rules",
    "rule_kind",
    "set_diag_sink",
]
