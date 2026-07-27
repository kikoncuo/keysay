"""Transcription history persistence."""

import json
import os
from datetime import datetime

CONFIG_DIR = os.path.expanduser("~/Library/Application Support/keysay")
HISTORY_PATH = os.path.join(CONFIG_DIR, "history.json")
# Append-only capture of (raw ASR, cleaned) pairs for retraining the corrector.
# Deliberately not subject to MAX_ENTRIES — see append_correction_pair.
CORRECTION_PAIRS_PATH = os.path.join(CONFIG_DIR, "correction_pairs.jsonl")
MAX_ENTRIES = 200


def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH) as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(entries: list[dict]) -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(HISTORY_PATH, "w") as f:
        json.dump(entries[-MAX_ENTRIES:], f, indent=2)


def add_entry(text: str, duration_s: float, model: str, raw_text: str = "") -> None:
    entries = load_history()
    entries.append({
        "timestamp": datetime.now().isoformat(),
        "text": text,
        "raw_text": raw_text,
        "duration_s": round(duration_s, 1),
        "model": model,
    })
    save_history(entries)


def clear_history() -> None:
    save_history([])


def append_correction_pair(
    raw_text: str, cleaned_text: str, gated: bool, model: str
) -> None:
    """Append one (raw ASR, cleaned) pair to the training-capture log.

    Kept separate from history.json, which is a fixed-size ring the UI rewrites
    on every dictation — real correction pairs are the scarcest input to
    improving the model and must not rotate away. This file is append-only
    JSONL and uncapped; prune it deliberately, not as a side effect of
    dictating.

    `gated` records that the regex pre-filter skipped the model, which makes
    the pair a genuine passthrough example rather than an unknown.
    """
    if not raw_text.strip():
        return
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CORRECTION_PAIRS_PATH, "a") as f:
        f.write(json.dumps({
            "timestamp": datetime.now().isoformat(),
            "raw": raw_text,
            "cleaned": cleaned_text,
            "gated": gated,
            "model": model,
        }, ensure_ascii=False) + "\n")
