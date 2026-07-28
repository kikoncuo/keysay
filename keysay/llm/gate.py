"""Cheap pre-filter deciding whether a transcription needs the correction model.

Most dictation is fluent and comes back from ASR already clean, so running a
language model over it only adds latency. This module answers "could this text
possibly contain a filler or a self-correction?" using literal cue matching.

The asymmetry matters: a false negative silently ships an uncorrected
disfluency to the user, while a false positive only costs one model call that
would have been a no-op anyway. So the cue lists are deliberately broad and
tuned for recall, not precision.
"""

import re

# Words that are fillers wherever they appear.
_UNAMBIGUOUS_FILLERS = [
    "um", "umm", "uh", "uhh", "erm", "ehm", "hmm",
    "eh", "ehh", "mmm", "esto", "osea",
]

# Words that are fillers or retraction cues in some uses and ordinary
# vocabulary in others ("no" as negation, "like" as a verb, "vale" as a price).
# Matching them costs a redundant model call; missing them ships a disfluency.
_AMBIGUOUS_CUES = [
    # Spanish
    "no", "bueno", "vale", "pues", "mira", "claro", "perdón", "perdon",
    "perdona", "espera", "espérate", "esperate", "mejor", "digo",
    "venga", "oye", "oyes",
    # English
    "like", "well", "actually", "wait", "sorry", "basically", "rather",
    "literally", "anyway",
]

_MULTIWORD_CUES = [
    "o sea", "es decir", "quiero decir", "en plan", "mejor dicho",
    "you know", "i mean", "sort of", "kind of", "scratch that",
    # Retractions that carry no filler word, only a hedge or a substitution
    # marker. Multiword so they cost little precision on fluent speech.
    "or maybe", "or rather", "make it", "instead", "más bien", "mas bien",
    "o quizás", "o quizas", "en vez de", "en lugar de", "a ver", "en fin",
]

# Cues that are fillers only at the very start of an utterance. Matching these
# anywhere would fire on most sentences ("the server was down, so we waited"),
# so they are anchored.
_LEADING_ONLY_RE = re.compile(r"^\s*(so|well|right|anyway|entonces)\b", re.IGNORECASE)

_FILLER_RE = re.compile(
    r"\b(" + "|".join(_UNAMBIGUOUS_FILLERS + _AMBIGUOUS_CUES) + r")\b",
    re.IGNORECASE | re.UNICODE,
)
_MULTIWORD_RE = re.compile(
    r"\b(" + "|".join(_MULTIWORD_CUES) + r")\b", re.IGNORECASE | re.UNICODE
)
# Trailing "..." or a stray dash often marks a truncated false start.
_TRAILING_BREAK_RE = re.compile(r"(\.{3}|…|\s-\s|\s--\s)")

# An adjacent repeated word ("no sé si si me cuadra", "mention that that
# training") is a disfluency carrying no cue word at all. Without this the gate
# silently skips the entire word-doubling class.
_DOUBLED_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE | re.UNICODE)


def needs_correction(text: str) -> bool:
    """True if `text` might contain a filler or self-correction.

    Returning True only means the correction model should run; it does not
    assert anything will change. Returning False asserts nothing needs
    removing, so this must never be True-negative on real disfluency.
    """
    if not text or not text.strip():
        return False
    return bool(
        _FILLER_RE.search(text)
        or _MULTIWORD_RE.search(text)
        or _DOUBLED_WORD_RE.search(text)
        or _LEADING_ONLY_RE.search(text)
        or _TRAILING_BREAK_RE.search(text)
    )
