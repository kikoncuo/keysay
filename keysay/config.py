"""Settings persistence for keysay."""

import json
import os
from dataclasses import dataclass, field, asdict

# learner is pure stdlib and imports nothing from keysay, so this direction is
# the only one that cannot cycle: the auto-learn engine derives rules, config
# stores them, and both apply them through the same function.
from keysay.autolearn.learner import apply_rules


CONFIG_DIR = os.path.expanduser("~/Library/Application Support/keysay")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")

SUPPORTED_LANGUAGES = [
    "Auto-detect",
    "English",
    "Spanish",
    "Chinese",
    "Cantonese",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
]

# Figures are MEASURED PEAK memory (mx.get_peak_memory) after transcribing 8 s
# of audio — the worst realistic case — not file size and not steady-state.
# Peak is what decides whether the machine swaps, so it is what the loaded-models
# bar reports. Full precision stays available: 4-bit is the default for the
# memory it saves, not because the quality is equivalent.
SUPPORTED_MODELS = [
    ("mlx-community/Qwen3-ASR-1.7B-4bit", "1.7B 4-bit (Recommended, 2.6 GB peak)", 2.64),
    ("Qwen/Qwen3-ASR-1.7B", "1.7B full precision (Best accuracy, 5.1 GB peak)", 5.13),
    ("Qwen/Qwen3-ASR-0.6B", "0.6B full precision (Lightest, 2.4 GB peak)", 2.41),
]

# VLM models for screen context extraction (Qwen3.5 VLM via mlx-vlm)
VLM_MODELS = [
    ("Enriqueag26/keysay-vlm-context-0.8B-8bit", "0.8B fine-tuned (~3 GB)", 3.0),
    ("mlx-community/Qwen3.5-0.8B-8bit", "0.8B base (~3 GB)", 3.0),
    ("mlx-community/Qwen3.5-2B-4bit", "2B 4-bit (~3 GB)", 3.0),
    ("mlx-community/Qwen3.5-4B-4bit", "4B 4-bit (~5 GB)", 5.0),
    ("mlx-community/Qwen3.5-9B-MLX-4bit", "9B 4-bit (~7 GB)", 7.0),
]

# Estimated RAM for ASR models (derived from SUPPORTED_MODELS)
ASR_RAM_ESTIMATES = {model_id: ram for model_id, _, ram in SUPPORTED_MODELS}

# Measured peak for the 0.8B 8-bit correction models, generating from a long
# rambling input. Both the deletion-only cleaner and the concise rewriter sit at
# the same figure.
CORRECTION_RAM_ESTIMATE = 1.14


def get_system_ram_gb() -> float:
    """Get total system RAM in GB (macOS)."""
    try:
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) / (1024 ** 3)
    except Exception:
        return 0.0

# Preset hotkeys (name, keycode, is_modifier)
HOTKEY_PRESETS = [
    ("Fn / Globe", 63, True),
    ("Right Option", 61, True),
    ("Left Option", 58, True),
    ("Right Command", 54, True),
    ("Left Command", 55, True),
    ("Right Shift", 60, True),
    ("Left Shift", 56, True),
    ("Right Control", 62, True),
    ("Left Control", 59, True),
    ("Caps Lock", 57, True),
]

DEFAULT_HOTKEY_KEYCODE = 61
DEFAULT_HOTKEY_NAME = "Right Option"


@dataclass
class Config:
    active: bool = True
    language: str = "Auto-detect"
    context_words: list[str] = field(default_factory=list)
    replacements: list[list[str]] = field(default_factory=list)  # [[find, replace], ...]
    # Rules auto-learned from the user's own edits, kept apart from the manual
    # list above so the two are never confused: what the user typed in Settings
    # is theirs, and what auto-learning wrote may be capped and evicted
    # (keysay/autolearn/commit.py) without ever touching their rules.
    learned_replacements: list[list[str]] = field(default_factory=list)
    model_id: str = "mlx-community/Qwen3-ASR-1.7B-4bit"
    hotkey_keycode: int = DEFAULT_HOTKEY_KEYCODE
    hotkey_name: str = DEFAULT_HOTKEY_NAME
    hotkey_is_modifier: bool = True
    pill_x: int = -1
    pill_y: int = -1
    vlm_enabled: bool = False
    vlm_model: str = "Enriqueag26/keysay-vlm-context-0.8B-8bit"
    correction_model: str = "Enriqueag26/keysay-transcription-cleaner-0.8B-v2"
    correction_preset: str = "none"
    # Skip the correction model when no filler or self-correction cue is found.
    # Off by default: it saves ~22% of model calls but misses ~10% of real
    # disfluencies, which no regex can catch (cue-less false starts).
    correction_gate: bool = False
    custom_prompts: dict[str, str] = field(default_factory=dict)  # preset_key → custom system prompt
    mic_device: int = -1  # -1 = system default
    clipboard_fallback: bool = True  # Copy to clipboard instead of Cmd+V when not in text field
    preserve_clipboard: bool = True  # Save and restore clipboard around paste
    dynamic_loading: bool = False  # Load models on demand, unload after each transcription
    developer_mode: bool = False  # Show live system logs in settings
    # Watch the pasted text for ~20 s and learn a substitution rule from any
    # correction the user makes to it. On by default: the whole value is that
    # the user never has to think about teaching it a name, and the rule
    # derivation refuses to learn anything it cannot fully explain (see
    # autolearn/learner.py). What it reads is bounded to the pasted region and
    # never persisted.
    autolearn_enabled: bool = True

    def save(self):
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls) -> "Config":
        if not os.path.exists(CONFIG_PATH):
            return cls()
        try:
            with open(CONFIG_PATH) as f:
                data = json.load(f)
            # Migrate old string context_words to list
            cw = data.get("context_words", [])
            if isinstance(cw, str):
                data["context_words"] = cw.split() if cw.strip() else []
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except (json.JSONDecodeError, TypeError):
            return cls()

    @property
    def language_for_asr(self) -> str | None:
        if self.language == "Auto-detect":
            return None
        return self.language

    @property
    def context_for_asr(self) -> str | None:
        """Space-separated context words for ASR."""
        if not self.context_words:
            return None
        return " ".join(self.context_words)

    def apply_replacements(self, text: str) -> str:
        """Apply find→replace pairs to transcribed text, whole words only.

        Delegates to autolearn.learner.apply_rules so there is exactly ONE
        word-boundary implementation: a rule the user typed in Settings and a
        rule auto-learned from an edit must behave identically, and the
        learner's idempotence gate checks its rules with the same function
        that will later apply them.

        Manual rules run first, so if both lists carry the same find-side the
        user's own rule is the one that decides the output.

        Semantics: case-sensitive, pairs applied in order, whole words only
        (plain str.replace used to match substrings — the rule Luis→Lluis
        turned "Luisa" into "Lluisa").
        """
        return apply_rules(
            text, list(self.replacements) + list(self.learned_replacements)
        )
