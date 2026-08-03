"""ASR engine using mlx-audio (Qwen3-ASR on Apple MLX).

Two constraints shape this file.

**Thread affinity.** From mlx 0.31.2 onward MLX streams are thread-local: a
model loaded on one thread cannot be used from another, and doing so raises
"There is no Stream(gpu, 1) in current thread". keysay loads models in a
background loader and transcribes from the hotkey handler — different threads —
so every MLX call here is funnelled onto one dedicated worker. Callers keep the
same blocking API; the hop is internal. Loading on the main thread instead would
freeze the UI for the whole load, and pinning mlx is a dead end (0.31.1 is the
last version without the change, and mlx-lm requires >= 0.31.2).

**No temp files.** mlx-audio accepts a numpy array directly, so audio no longer
round-trips through a WAV on disk. That removes soundfile from the hot path — a
missing soundfile silently broke every transcription while the microphone
appeared to be working fine.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

logger = logging.getLogger(__name__)

# 4-bit by default: 1.63 GB active vs 4.09 GB full precision, and faster with it
# (81 ms vs 108 ms on 4 s of audio). On a machine also holding a VLM and a
# correction model, the 2.5 GB saved matters more than the quality delta.
DEFAULT_MODEL = "mlx-community/Qwen3-ASR-1.7B-4bit"


class ASREngine:
    """Wrapper around mlx-audio's Qwen3-ASR model."""

    def __init__(self):
        self._model = None
        self._model_id: str | None = None
        # max_workers=1 — all MLX work is serialised onto this single thread.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-mlx")

    def _run(self, fn, *args, **kwargs):
        """Execute fn on the dedicated MLX thread and propagate its result."""
        return self._pool.submit(fn, *args, **kwargs).result()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_id(self) -> str | None:
        return self._model_id

    def load_model(self, model_id: str = DEFAULT_MODEL):
        """Load (or reload) the ASR model on the MLX worker thread."""
        return self._run(self._load_model_impl, model_id)

    def _load_model_impl(self, model_id: str = DEFAULT_MODEL):
        if self._model is not None and self._model_id == model_id:
            logger.debug("Model already loaded: %s", model_id)
            return

        # Call the impl directly — we are already ON the worker, and the public
        # unload_model() submits to that same single-worker pool, so going
        # through it would make the thread wait on itself.
        self._unload_model_impl()

        logger.info("Loading ASR model %s ...", model_id)
        from mlx_audio.stt.generate import load_model

        self._model = load_model(model_id)
        self._model_id = model_id
        logger.info("ASR model loaded successfully.")

    def transcribe(
        self,
        audio_array: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        context: str | None = None,
    ) -> str:
        """Transcribe an audio array to text.

        Args:
            audio_array: float32 numpy array (mono).
            sample_rate: Sample rate of the audio (default 16 kHz).
            language: Language hint (e.g. "English"), or None for auto-detect.
            context: Space-separated hint words that bias recognition. keysay
                feeds this from the VLM's reading of the screen, which is how
                on-screen names and jargon get transcribed correctly.

        Returns:
            Transcribed text string.
        """
        return self._run(self._transcribe_impl, audio_array, sample_rate,
                         language, context)

    def _transcribe_impl(self, audio_array, sample_rate, language, context) -> str:
        if self._model is None:
            raise RuntimeError("ASR model is not loaded. Call load_model() first.")
        if audio_array.size == 0:
            logger.warning("Empty audio array — returning empty string.")
            return ""

        kwargs = {}
        if language:
            kwargs["language"] = language
        if context:
            # Qwen3-ASR takes recognition context through the system prompt.
            kwargs["system_prompt"] = context

        logger.debug(
            "Transcribing %.2f s of audio (lang=%s, context=%s)...",
            len(audio_array) / sample_rate, language, bool(context),
        )
        result = self._model.generate(audio_array, **kwargs)
        text = (getattr(result, "text", None) or "").strip()
        logger.debug("Transcription result: %r", text)
        return text

    def unload_model(self):
        """Release the model and free memory.

        Runs on the MLX thread too: freeing arrays is an MLX operation and has
        the same thread affinity as creating them.
        """
        return self._run(self._unload_model_impl)

    def _unload_model_impl(self):
        if self._model is not None:
            logger.info("Unloading ASR model.")
            self._model = None
            self._model_id = None
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
