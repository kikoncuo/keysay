"""Where a learned rule is saved, and what else it changes.

Split out of app.py so the policy is testable without a Qt event loop: the one
function here takes a Config and returns a NEW Config, touching nothing else.
No I/O, no widgets — the caller saves the result and journals the outcome.

Two destinations, decided by learner.rule_kind:

  formatting ("jose" → "José")  — the ASR heard the right word and only got the
      casing or the accent wrong. Feeding "José" back as a recognition hint
      cannot help, because the model already produced that word. Replacement
      only.

  respell ("Luis" → "Lluis")    — the ASR does not know this spelling at all.
      Saved as a replacement AND appended to Config.context_words, which is
      what reaches Qwen3-ASR as the system prompt (see asr/engine.py), so
      recognition itself gets a chance to improve instead of relying on
      post-hoc substitution forever.

Nothing in this package may import PyQt6 (see the package docstring); this
module also avoids importing Config, using dataclasses.replace so the type it
is handed stays the caller's business.
"""

from __future__ import annotations

from dataclasses import replace as _dataclass_replace

from keysay.autolearn.learner import merge_rules, rule_kind

# Learned rules apply to every future transcription, so an unbounded list is an
# unbounded liability: 50 is far more than a user will ever verify by eye, and
# the oldest are the ones they have had the most chances to notice and remove.
# Only genuinely new finds count against it — re-learning a word already in the
# list updates that entry in place and cannot push anything out.
LEARNED_CAP = 50


def commit_rule(config, find: str, replace: str):
    """Return a copy of `config` with one learned rule saved and routed.

    Pure: `config` is never mutated, and its lists are copied rather than
    extended, so a caller holding the old object (the open Settings dialog, a
    test) still sees exactly what it had.
    """
    merged, _actions = merge_rules(config.learned_replacements, [(find, replace)])
    if len(merged) > LEARNED_CAP:
        # Evict oldest. merge_rules appends, so the front of the list is the
        # least recently learned.
        merged = merged[-LEARNED_CAP:]

    context_words = list(config.context_words)
    if rule_kind(find, replace) == "respell" and replace not in context_words:
        context_words.append(replace)

    return _dataclass_replace(
        config, learned_replacements=merged, context_words=context_words
    )
