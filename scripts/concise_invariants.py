"""Safety invariants for the rambling -> concise-message task.

The corrector is deletion-only: the output is the input minus spans, so it can
never invent anything. This task is different — it rewrites, reorders and adds
function words — so that guarantee is gone and a new one is needed.

The replacement is entity preservation. A rewrite may restructure freely, but
every fact-bearing token must survive:

  - people and proper nouns  (Laura, Lluis, Accenture, Madrid)
  - numbers and quantities   (5, 200, cinco)
  - times and dates          (Tuesday, 9:30, jueves, martes)
  - identifiers              (PR, API, DNI, WhatsApp)

Dropping one loses information the speaker gave. Introducing one is a
hallucination — the failure mode that matters most, because the user pastes the
result without seeing the original.

Casing and acronym normalisation (pr -> PR) is allowed and expected, so entity
matching is case-insensitive.
"""

import re
import unicodedata

# Tokens that look like facts rather than glue.
_NUM_RE = re.compile(r"\b\d[\d.,:/-]*\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")

_TIME_WORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "lunes", "martes", "miércoles", "miercoles", "jueves", "viernes", "sábado",
    "sabado", "domingo", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre",
    "today", "tomorrow", "yesterday", "hoy", "mañana", "manana", "ayer",
}

_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand",
    "uno", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho",
    "nueve", "diez", "once", "doce", "veinte", "treinta", "cuarenta", "cincuenta",
    "cien", "ciento", "mil",
}

# Words that are capitalised for position, not because they are names.
_SENTENCE_STARTERS = {
    "hey", "hi", "hello", "please", "the", "a", "an", "i", "we", "you", "it",
    "so", "and", "but", "can", "could", "would", "let", "do", "did", "is", "are",
    "hola", "oye", "por", "el", "la", "los", "las", "un", "una", "y", "pero",
    "que", "si", "no", "es", "son", "puedes", "podrías", "podrias", "vale",
    "buenos", "buenas", "gracias", "necesito", "quiero", "voy", "he", "ha",
}


def _fold(word: str) -> str:
    """Case-, accent- and apostrophe-insensitive key for comparison.

    Apostrophes are dropped because ASR writes contractions without them while a
    rewrite restores them: raw "im running late" becomes "I'm running late".
    Without folding them away, the capitalised "I'm" reads as a proper noun the
    speaker never said, and every contraction gets reported as a hallucination.
    """
    w = unicodedata.normalize("NFD", word.lower()).replace("'", "").replace("’", "")
    return "".join(c for c in w if unicodedata.category(c) != "Mn")


def _strip_possessive(word: str) -> str:
    """Tuesday's -> Tuesday. A possessive is the same entity."""
    return re.sub(r"['’]s$", "", word)


def entities(text: str) -> set[str]:
    """Fact-bearing tokens: proper nouns, numbers, dates, acronyms.

    Sentence-initial position is detected structurally rather than by an
    allowlist of common openers — a rewrite reorders clauses freely, so any
    word can end up capitalised at the start of a sentence. Treating those as
    proper nouns produced false hallucination reports.
    """
    found = set()
    # Mark which token indices begin a sentence.
    starters = set()
    idx, expect_start = 0, True
    for tok in re.finditer(r"[\w'’]+|[.!?¿¡\n]", text, re.UNICODE):
        s = tok.group()
        if re.fullmatch(r"[\w'’]+", s, re.UNICODE):
            if expect_start:
                starters.add(idx)
            expect_start = False
            idx += 1
        else:
            # ¿ and ¡ open a sentence; . ! ? close one — either way the next
            # word sits in a position where capitalisation means nothing.
            expect_start = True

    for i, raw_w in enumerate(re.findall(r"[\w'’]+", text, re.UNICODE)):
        w = _strip_possessive(raw_w)
        low = w.lower()
        if _NUM_RE.fullmatch(w) or low in _NUMBER_WORDS or low in _TIME_WORDS:
            found.add(_fold(w))
        elif _ACRONYM_RE.fullmatch(w):
            found.add(_fold(w))
        elif w[:1].isupper() and i not in starters and low not in _SENTENCE_STARTERS:
            found.add(_fold(w))
    return found


def check(raw: str, concise: str, reference: str | None = None) -> dict:
    """Compare entities between a rambling input and its concise rewrite.

    `invented` is the important one — entities appearing in the output that the
    speaker never said. `dropped` is a softer signal: rambling speech repeats
    itself, so a rewrite legitimately collapses duplicates, and a name the
    speaker addressed may be folded into a greeting.

    An output entity counts as invented only if its folded form appears nowhere
    in the input. Case and acronym normalisation ("pr" -> "PR") is expected of a
    good rewrite and must not be reported as a hallucination.
    """
    src, out = entities(raw), entities(concise)
    raw_words = {_fold(_strip_possessive(w)) for w in re.findall(r"[\w'’]+", raw, re.UNICODE)}
    out_words = {_fold(_strip_possessive(w)) for w in re.findall(r"[\w'’]+", concise, re.UNICODE)}

    # Proper nouns are found by capitalisation, which raw ASR often does not
    # supply — an all-lowercase input yields no entities at all, so a dropped
    # name cannot be detected from `raw` alone. When a reference rewrite is
    # available (evaluation, not generation) its entities name the facts that
    # were really in the utterance, so use those as the ground truth.
    if reference is not None:
        for e in entities(reference):
            if e in raw_words:
                src.add(e)

    new = {e for e in out - src if e not in raw_words}

    # Severity is not uniform. Inventing a name or company sends a message
    # about the wrong person; reformatting "seis y cuarto" as "6:15" is what a
    # good rewrite is supposed to do. Numbers and dates are reported separately
    # so numeral normalisation is not treated as a hallucination.
    def numeric(e):
        return bool(_NUM_RE.fullmatch(e)) or e in _NUMBER_WORDS or e in _TIME_WORDS

    # A numeric entity in the output is normalisation only if the input had
    # something to normalise. "seis y cuarto" -> "6:15" is fine; "cuando pueda"
    # -> "antes del viernes" invents a deadline the speaker never gave, which
    # is as damaging as inventing a name.
    src_has_anchor = any(numeric(e) for e in src)
    invented_names = sorted(e for e in new if not numeric(e))
    if not src_has_anchor:
        invented_names += sorted(e for e in new if numeric(e))
        numeric_changes = []
    else:
        numeric_changes = sorted(e for e in new if numeric(e))
    # An input entity counts as dropped only if it appears nowhere in the
    # output *text*, not merely outside the output's entity set. Rewriting
    # meta-narration into direct address moves the name to sentence-initial
    # position ("decirle a Carlos que revise" -> "Carlos, revisa"), where
    # `entities` deliberately ignores capitalisation. Comparing entity sets
    # alone reported that as a dropped name — penalising exactly the
    # transformation this task exists to perform.
    dropped = sorted(e for e in src if e not in out_words)
    return {
        "invented_names": invented_names,      # hard failure: never acceptable
        "numeric_changes": numeric_changes,    # warning: often normalisation
        "invented": sorted(new),
        "dropped": dropped,
        "dropped_names": sorted(e for e in dropped if not numeric(e)),
        "kept": sorted(src & out),
        "ok": not invented_names,
    }


# Speaker is composing a message TO the named person. Rewriting into direct
# address ("Hey Laura! ...") is correct and is the point of the task.
_COMPOSE_RE = re.compile(
    r"\b(quer[íi]a decirle a|quiero decirle a|iba a decirle a|quer[íi]a preguntarle a|"
    r"quiero preguntarle a|i wanted to tell|i want to tell|i need to tell|"
    r"i was going to tell|i wanted to ask|i need to ask|i wanted to say to)\s+(\w+)",
    re.IGNORECASE)

# Speaker is talking to the READER and asking them to pass something on. The
# message belongs to the reader, not the third party — re-addressing it sends it
# to the wrong person.
_RELAY_RE = re.compile(
    r"\b(d[íi]le a|d[íi]les a|preg[úu]ntale a|com[ée]ntale a|av[íi]sa a|"
    r"please tell|tell|ask|let)\s+(\w+)\s+(que|that|to|know|the|his|her|their|"
    r"about|if|whether|i|we|it|there|el|la|los|las|si|lo)\b",
    re.IGNORECASE)


def relay_target(raw: str) -> str | None:
    """The third party a relay instruction names, if the speaker is relaying.

    Returns None when the speaker is composing directly to the person, so the
    two constructions are never confused:
      "quería decirle a Carmen que..."  -> None   (message is FOR Carmen)
      "dile a Carmen que..."            -> carmen (message is for the reader)
    """
    if _COMPOSE_RE.search(raw):
        return None
    m = _RELAY_RE.search(raw)
    return _fold(m.group(2)) if m else None


def relay_preserved(raw: str, concise: str) -> bool:
    """False if a relay message was re-addressed to the third party.

    "dile a Carmen que he dejado las llaves" must not become
    "Carmen, he dejado las llaves" — that changes who receives the message.
    Every entity survives, so the entity check cannot see this.
    """
    target = relay_target(raw)
    if not target:
        return True
    opening = re.match(r"\s*(?:hola|hey|hi|buenas)?\s*,?\s*([\w'’]+)", concise, re.IGNORECASE)
    return not (opening and _fold(opening.group(1)) == target)


def compression(raw: str, concise: str) -> float:
    """Output words as a fraction of input words. Lower is terser."""
    r = len(re.findall(r"\w+", raw))
    c = len(re.findall(r"\w+", concise))
    return c / r if r else 1.0
