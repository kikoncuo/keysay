"""Substitution-rule derivation engine for keysay auto-learning.

Given the text keysay pasted into a target app and the (possibly edited) text
found in the same region ~20s later, derive [find, replace] rules worth adding
to Config.replacements — or nothing, when learning would be wrong.

This module is pure stdlib and imports nothing from keysay: Config imports it
(for apply_rules), so the dependency has to point this way or the package
would not import at all. It must also never import PyQt6 — the auto-learn
watcher calls into it from a background thread, and touching Qt off the main
thread segfaulted the app during development.

Design decisions (each enforced by tests in tests/test_autolearn_learner.py):

POLICY: per-word rules for multi-word edits.
  ("call maria lopez" -> "call María López") learns TWO rules
  [("maria","María"), ("lopez","López")] rather than one two-word rule.
  Rationale:
    (a) Config.apply_replacements applies pairs independently, so a two-word
        rule only fires when the ASR emits the exact same two-word span with
        identical spacing; per-word rules also fix "maria" when she appears
        without "lopez".
    (b) Each word passes the same safety gates (length, stopword, similarity)
        independently — a two-word find-side could smuggle a stopword through.
    (c) Idempotence still holds: applying both rules reproduces the edit.

POLICY: insertions and deletions are never vocabulary.
  A deleted or inserted word is style/content editing, not a mis-transcription,
  so it produces no rule. Because we also require the returned rule set to
  fully reproduce the edited word sequence (idempotence gate), ANY edit that
  mixes insert/delete with replacements returns [] — we only learn from edits
  we can explain completely.

POLICY: word-boundary application.
  apply_rules() below is the single word-boundary implementation in keysay;
  Config.apply_replacements delegates to it. It replaced plain str.replace,
  which matched substrings: a learned rule ("Luis","Lluis") corrupted "Luisa"
  into "Lluisa" (verified), and chained rules cascaded unpredictably.

POLICY: two kinds of rule, two destinations (see rule_kind).
  A pure case/accent fix cannot be fixed upstream — the ASR heard the right
  word — so it is only ever a replacement. A respelling means the ASR does not
  know the word at all, so the corrected spelling is also worth feeding back
  as an ASR context word.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# --- thresholds ------------------------------------------------------------

# Minimum char-level similarity (on case/accent-folded forms) between a pasted
# word and its aligned edited word for the pair to count as a *correction* of
# the same word rather than a substitution of a different word.
WORD_SIM_THRESHOLD = 0.5

# Minimum fraction of words that survive alignment (equal or plausibly
# corrected) relative to the longer of the two texts. Below this the user
# rewrote the message and nothing should be learned.
TEXT_SIM_THRESHOLD = 0.6

# Find-sides shorter than this are too dangerous to auto-learn.
MIN_FIND_LEN = 3

# --- stopword guard (es + en) ---------------------------------------------
# Learning a rule whose find-side is one of these would poison
# apply_replacements for every future transcription.

STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
    "in", "on", "at", "to", "of", "for", "with", "from", "by", "as",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "it", "its", "he", "she", "we", "you", "they", "them", "him", "her",
    "his", "hers", "our", "ours", "your", "yours", "their", "theirs",
    "me", "my", "mine", "us", "i",
    "this", "that", "these", "those", "there", "here",
    "not", "no", "yes", "do", "does", "did", "done", "doing",
    "so", "up", "out", "all", "any", "some", "can", "could", "will",
    "would", "shall", "should", "may", "might", "must",
    "have", "has", "had", "get", "got", "than", "too", "very", "just",
    "about", "into", "over", "under", "again", "more", "most", "other",
    "what", "which", "who", "whom", "how", "why", "where",
}

STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "lo",
    "de", "del", "al", "a", "en", "y", "o", "u", "e", "ni",
    "que", "como", "cuando", "donde", "quien", "quienes", "cual", "cuales",
    "es", "son", "era", "eran", "fue", "fueron", "ser", "soy", "eres",
    "esta", "estas", "este", "estos", "esto", "esa", "ese", "eso",
    "estar", "estoy", "hay", "ha", "han", "has", "he", "hemos",
    "con", "por", "para", "sin", "sobre", "entre", "hasta", "desde",
    "se", "su", "sus", "mi", "mis", "tu", "tus", "te", "me", "nos", "os",
    "le", "les", "les", "no", "si", "ya", "muy", "mas", "pero", "sino",
    "todo", "toda", "todos", "todas", "otro", "otra", "otros", "otras",
    "tambien", "porque", "aunque", "mientras", "durante", "ante", "tras",
}

_STOPWORDS = STOPWORDS_EN | STOPWORDS_ES

# --- helpers ---------------------------------------------------------------

# Word tokens: letters/digits/underscore runs, allowing internal
# apostrophes and hyphens ("don't", "Jean-Luc"). Unicode-aware.
_WORD_RE = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """Extract word tokens, dropping punctuation and whitespace."""
    return _WORD_RE.findall(text)


def _fold(word: str) -> str:
    """Casefold + strip accents/diacritics, for alignment and guards."""
    decomposed = unicodedata.normalize("NFD", word.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _char_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _find_side_is_safe(find: str) -> bool:
    """Reject find-sides that would poison apply_replacements: too short,
    or a common es/en word (checked case- and accent-insensitively, so a
    learned rule for "El" or "él" is rejected just like "el")."""
    folded = _fold(find)
    if len(folded) < MIN_FIND_LEN:
        return False
    if folded in _STOPWORDS or find.casefold() in _STOPWORDS:
        return False
    return True


# --- core API --------------------------------------------------------------

def derive_rules(pasted: str, later: str) -> list[tuple[str, str]]:
    """Derive substitution rules from an observed edit.

    Returns [(find, replace), ...] worth adding to Config.replacements,
    or [] when learning would be wrong (rewrite, insertion/deletion,
    punctuation-only edit, ambiguous or unsafe rule).
    """
    rules, _gate = derive_rules_explained(pasted, later)
    return rules


def derive_rules_explained(
    pasted: str, later: str
) -> tuple[list[tuple[str, str]], str]:
    """derive_rules, plus the NAME of the gate that rejected the edit.

    The real implementation; derive_rules is the thin wrapper. Split this way
    on purpose rather than duplicated into a diagnostic twin: a second copy of
    these gates would drift from the one the app actually runs, and the whole
    point of the name is to be believed.

    The gate name is a fixed identifier, never anything derived from the user's
    text — it is written to debug.log (see autolearn/diag.py). One of:

      no-words     one side tokenised to nothing (the field was emptied — in
                   Slack that is what pressing Enter to send does)
      no-word-edit only punctuation or whitespace changed
      span-mismatch  a replaced run of words changed length: a rewrite
      unrelated-word a word was swapped for a different word, not corrected
      rewrite-threshold  too little of the text survived the edit
      insert-delete-only  words were added or removed, nothing was corrected
      ambiguous    the same find-side maps to two replacements in one edit
      idempotence  the candidate rules do not reproduce the edit exactly
      unsafe-find  every candidate's find-side is a stopword or too short
      ok           rules were derived
    """
    p_words = _tokenize(pasted)
    l_words = _tokenize(later)
    if not p_words or not l_words:
        return [], "no-words"
    if p_words == l_words:
        # Punctuation/whitespace-only edit — not worth a rule.
        return [], "no-word-edit"

    # Align on folded forms so a pure accent/case fix still aligns as "equal"
    # and counts toward similarity instead of against it.
    p_folded = [_fold(w) for w in p_words]
    l_folded = [_fold(w) for w in l_words]
    sm = SequenceMatcher(None, p_folded, l_folded, autojunk=False)

    candidates: list[tuple[str, str]] = []
    aligned = 0  # words matched or plausibly corrected

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            aligned += i2 - i1
            for k in range(i2 - i1):
                pw, lw = p_words[i1 + k], l_words[j1 + k]
                if pw != lw:
                    # Same folded form, different surface: accent/case fix.
                    candidates.append((pw, lw))
        elif tag == "replace":
            if (i2 - i1) != (j2 - j1):
                # Unequal span sizes: can't form 1:1 word rules — rewrite.
                return [], "span-mismatch"
            for k in range(i2 - i1):
                pw, lw = p_words[i1 + k], l_words[j1 + k]
                sim = _char_similarity(_fold(pw), _fold(lw))
                if sim < WORD_SIM_THRESHOLD:
                    # Word swapped for an unrelated word — content change,
                    # not a transcription fix. Don't learn anything.
                    return [], "unrelated-word"
                aligned += 1
                candidates.append((pw, lw))
        # insert / delete: style or new content, never vocabulary — no rule.

    # Heavy-rewrite gate: too little of the text survived the edit.
    if aligned / max(len(p_words), len(l_words)) < TEXT_SIM_THRESHOLD:
        return [], "rewrite-threshold"

    if not candidates:
        # Only insertions/deletions happened (word added/removed, or a new
        # sentence typed after ours) — nothing to learn.
        return [], "insert-delete-only"

    # Deduplicate; a find mapping to two different replacements in the same
    # edit is ambiguous — refuse to learn.
    rule_map: dict[str, str] = {}
    for find, repl in candidates:
        if find in rule_map and rule_map[find] != repl:
            return [], "ambiguous"
        rule_map[find] = repl

    # Idempotence gate: the candidate set must fully explain the edit.
    # Applying it word-by-word to the pasted words must yield the edited
    # words exactly; this also rejects edits that mixed a replacement with
    # an insertion or deletion, and rejects a rule that would wrongly hit
    # an unedited occurrence of the same word elsewhere in the text.
    reproduced = [rule_map.get(w, w) for w in p_words]
    if reproduced != l_words:
        return [], "idempotence"

    # Safety guard: drop rules whose find-side is a short/common word.
    rules = [
        (find, repl)
        for find, repl in rule_map.items()
        if find != repl and _find_side_is_safe(find)
    ]
    return (rules, "ok") if rules else ([], "unsafe-find")


def rule_kind(find: str, replace: str) -> str:
    """Classify a rule by what the ASR actually got wrong. Decides where the
    rule is saved.

    "formatting" — the folded forms are equal ("jose"/"José", "word"/"Word",
        "café"/"cafe"): the ASR heard the right word and only the casing or
        the accent is off. Feeding "José" back as an ASR context word cannot
        help, because the model already produced that word — so a formatting
        rule is saved as a replacement ONLY.

    "respell" — the folded forms differ ("Luis"/"Lluis"): the ASR does not
        know this spelling at all. Saved as a replacement AND appended to
        Config.context_words, so recognition itself has a chance to improve
        instead of relying on post-hoc substitution forever.
    """
    return "formatting" if _fold(find) == _fold(replace) else "respell"


# --- integration with Config.replacements ----------------------------------

def classify_rule(
    rule: tuple[str, str], existing: list[list[str]]
) -> str:
    """Classify a learned rule against Config.replacements.

    Returns:
      "duplicate" — same find, same replace: nothing to do.
      "update"    — same find, DIFFERENT replace: must overwrite in place,
                    not append (appending would leave a dead earlier pair
                    or, with substring application, chain unpredictably).
      "new"       — find not present: append.
    """
    find, repl = rule
    for pair in existing:
        if len(pair) == 2 and pair[0] == find:
            return "duplicate" if pair[1] == repl else "update"
    return "new"


def merge_rules(
    existing: list[list[str]], learned: list[tuple[str, str]]
) -> tuple[list[list[str]], list[tuple[tuple[str, str], str]]]:
    """Merge learned rules into a copy of Config.replacements.

    Returns (merged, actions) where actions is [(rule, action), ...] with
    action in {"new", "update", "duplicate"}.
    """
    merged = [list(p) for p in existing]
    actions: list[tuple[tuple[str, str], str]] = []
    for rule in learned:
        action = classify_rule(rule, merged)
        actions.append((rule, action))
        if action == "new":
            merged.append([rule[0], rule[1]])
        elif action == "update":
            for pair in merged:
                if len(pair) == 2 and pair[0] == rule[0]:
                    pair[1] = rule[1]
                    break
        # duplicate: no-op
    return merged, actions


# --- boundary-safe application ---------------------------------------------

def apply_rules(text: str, rules: list[list[str]] | list[tuple[str, str]]) -> str:
    """Word-boundary-safe replacement. The ONE implementation —
    Config.apply_replacements delegates here so a rule behaves identically
    whether it was typed in Settings or learned from an edit.

    It replaced plain str.replace, which matched substrings:
        ("Luis" -> "Lluis") corrupted "Luisa" -> "Lluisa".

    (?<!\\w) / (?!\\w) lookarounds are used instead of \\b so the escaped
    find-side may safely start/end with non-word chars ("c++", "@luis" get a
    \\b assertion that can never match), and Python's Unicode \\w keeps
    accented letters inside the word ("José" does not end at the "s"). The
    replacement goes through a lambda so backslashes and \\g in user text are
    never interpreted as escapes.

    Semantics: case-sensitive, pairs applied in order, malformed pairs
    ignored.
    """
    for pair in rules:
        if len(pair) == 2 and pair[0]:
            find, repl = pair[0], pair[1]
            pattern = r"(?<!\w)" + re.escape(find) + r"(?!\w)"
            text = re.sub(pattern, lambda _m, r=repl: r, text)
    return text
