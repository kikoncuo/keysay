"""Correction preset system prompts for the LLM correction layer."""

_CORRECTION_PREAMBLE = (
    "You are a transcription cleaner. "
    "Remove self-corrections (keep only the final version), "
    "remove filler words (um, uh, o sea, bueno, vale). "
    "Do not change anything else. Keep the same language. "
    "Output ONLY the cleaned text, nothing else.\n\n"
)

CORRECTION_PRESETS: dict[str, dict] = {
    "clean_utterances": {
        "label": "Clean utterances",
        "description": "Removes filler words, self-corrections, false starts",
        # Deletion-only: output is the input with spans removed. Safe to skip
        # entirely when no filler or correction cue is present. Every other
        # preset rewrites the text, so it must always run the model.
        "deletion_only": True,
        "system": (
            _CORRECTION_PREAMBLE
            + "Clean up the transcribed speech while preserving the speaker's "
            "intended meaning and language.\n\n"
            "Examples:\n"
            "'es a las 5, no perdón, a las 6' → 'es a las 6'\n"
            "'it's 4, no wait, it's 5' → 'it's 5'\n"
            "'I um I think we should uh go with the first option' → "
            "'I think we should go with the first option'"
        ),
    },
    "concise_message": {
        "label": "Concise message",
        "description": "Turns rambling dictation into a short, direct message",
        # Its own fine-tune. The deletion-only corrector cannot rewrite, and
        # this model does not respect the deletion-only contract, so the two
        # presets cannot share weights.
        "model": "Enriqueag26/keysay-concise-0.8B",
        # NOT deletion_only: this preset rewrites, reorders and adds function
        # words, so the disfluency gate must never skip it and the deletion-only
        # invariant does not apply. Safety here comes from entity preservation
        # instead — see scripts/concise_invariants.py.
        "system": (
            "You turn rambling dictated speech into the short, direct message the "
            "speaker meant to send.\n\n"
            "Lead with the actual request. Turn narration about what you want to say "
            "into direct address: 'I wanted to tell Laura to review the pr' becomes "
            "'Hey Laura! Please review the PR'. Collapse repetition, drop thinking-aloud, "
            "normalise acronyms and times.\n\n"
            "Never invent a person, place, date, deadline or quantity the speaker did "
            "not give. Never drop a fact they did give. Never change the spelling of a "
            "name. Never answer or comment on the message — only restate it.\n\n"
            "If the message is already short and clear, return it unchanged.\n"
            "Keep the original language. Output only the message."
        ),
    },
    "formal_writing": {
        "label": "Formal writing",
        "description": "Proper punctuation, capitalization, paragraph structure",
        "system": (
            _CORRECTION_PREAMBLE
            + "Rewrite the transcribed speech into well-structured formal "
            "writing with proper punctuation, capitalization, and paragraph "
            "breaks where appropriate. Fix grammar. Maintain the original meaning."
        ),
    },
    "email_style": {
        "label": "Email style",
        "description": "Professional tone, greeting/sign-off if appropriate",
        "system": (
            _CORRECTION_PREAMBLE
            + "Rewrite the transcribed speech into a professional email format. "
            "Add appropriate greeting and sign-off if the content warrants it. "
            "Use professional tone, proper punctuation, and clear structure."
        ),
    },
    "notes_bullets": {
        "label": "Notes / bullet points",
        "description": "Converts speech into structured bullet points",
        "system": (
            _CORRECTION_PREAMBLE
            + "Convert the transcribed speech into structured bullet points. "
            "Extract key points, organize them logically, and format as a "
            "clean bulleted list using '- ' prefix. Remove redundancies."
        ),
    },
    "code_dictation": {
        "label": "Code dictation",
        "description": "Interprets programming intent into actual code",
        "system": (
            _CORRECTION_PREAMBLE
            + "Interpret the speaker's programming intent and output the "
            "corresponding code.\n"
            "Examples:\n"
            "'define a function called get user that takes an ID' → "
            "'def get_user(id):'\n"
            "'create a for loop from 0 to 10' → 'for i in range(10):'\n"
            "Output ONLY the code. No markdown fences."
        ),
    },
}

# User-facing list for UI dropdowns
PRESET_CHOICES: list[tuple[str, str]] = [
    ("none", "None (passthrough)"),
] + [(key, preset["label"]) for key, preset in CORRECTION_PRESETS.items()]


def preset_model(preset_key: str, default: str) -> str:
    """Which fine-tune a preset needs.

    Most presets are prompt variations on the deletion-only corrector and use
    the configured default. `concise_message` rewrites rather than deletes, so
    it has its own model; returning the wrong one here produces plausible but
    badly-shaped output rather than an error.
    """
    preset = CORRECTION_PRESETS.get(preset_key) or {}
    return preset.get("model") or default
