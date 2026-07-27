"""Invariants that every transcription-cleaner training label must satisfy.

The corrector's system prompt promises "Never rephrase. Never add words." A
label that reorders or introduces words teaches the opposite, so the generator
must reject those pairs instead of shipping them.

The core invariant is deletion-only: the cleaned output must be obtainable from
the raw input by deleting spans. At word level that means the output tokens are
a *subsequence* of the input tokens — same words, same order, some removed.
Punctuation and casing are exempt; removing a leading filler legitimately
re-capitalises the next word.
"""

import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    """Case-folded word tokens, ignoring punctuation and whitespace."""
    return _WORD_RE.findall(text.lower())


def is_deletion_only(raw: str, cleaned: str) -> bool:
    """True if `cleaned` can be produced from `raw` by deleting words only."""
    remaining = iter(tokens(raw))
    return all(token in remaining for token in tokens(cleaned))


def added_words(raw: str, cleaned: str) -> list[str]:
    """Words present in `cleaned` that `raw` cannot account for.

    Empty for a pure reordering, which `is_deletion_only` still rejects — use
    this only to explain *why* a pair failed.
    """
    pool = list(tokens(raw))
    extra = []
    for token in tokens(cleaned):
        if token in pool:
            pool.remove(token)
        else:
            extra.append(token)
    return extra


def violations(pairs) -> list[tuple[int, str, str, str]]:
    """Return (index, raw, cleaned, reason) for every pair failing the invariant."""
    failures = []
    for i, (raw, cleaned) in enumerate(pairs):
        if is_deletion_only(raw, cleaned):
            continue
        extra = added_words(raw, cleaned)
        reason = (
            f"introduces words not in the input: {', '.join(extra)}"
            if extra
            else "reorders words from the input"
        )
        failures.append((i, raw, cleaned, reason))
    return failures
