"""Main application: single poll timer drives everything on the main thread."""

import logging
import os
import sys
import threading

from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication

from keysay.config import Config
from keysay.llm.gate import needs_correction

logger = logging.getLogger(__name__)


class KeysayApp(QObject):
    """Central orchestrator — one poll timer, no cross-thread signals for hotkey."""

    _sig_model_loaded = pyqtSignal()
    _sig_model_error = pyqtSignal(str)
    _sig_transcription_done = pyqtSignal(str)
    _sig_transcription_error = pyqtSignal(str)
    _sig_vlm_loaded = pyqtSignal()
    _sig_vlm_error = pyqtSignal(str)
    _sig_corrector_loaded = pyqtSignal()
    _sig_corrector_error = pyqtSignal(str)
    _sig_download_started = pyqtSignal(str)
    _sig_history_updated = pyqtSignal()
    # Emitted from the auto-learn watcher THREAD. Its only job is to get the
    # derived rules onto the main thread — the watcher must never touch a
    # widget itself (that segfaulted the app during development).
    _sig_autolearn_rules = pyqtSignal(list, str)
    # A rule was committed. Only the open Settings dialog cares: it rebuilds
    # Config from its widgets on every auto-save, so without this it would
    # erase a rule saved while it was open. (learned_replacements, context_words)
    _sig_learned_committed = pyqtSignal(list, list)

    def __init__(self):
        super().__init__()
        self._app = QApplication(sys.argv)
        self._app.setQuitOnLastWindowClosed(False)

        # Set app icon (Qt windows + macOS dock)
        from PyQt6.QtGui import QIcon
        icon_path = os.path.join(os.path.dirname(__file__), "ui", "icon.png")
        if os.path.exists(icon_path):
            self._app.setWindowIcon(QIcon(icon_path))
            try:
                from AppKit import NSApplication, NSImage
                ns_icon = NSImage.alloc().initWithContentsOfFile_(icon_path)
                if ns_icon:
                    NSApplication.sharedApplication().setApplicationIconImage_(ns_icon)
            except Exception:
                pass

        self._config = Config.load()

        # Backend
        from keysay.asr.engine import ASREngine
        from keysay.audio.recorder import Recorder
        from keysay.hotkey.cgevent_listener import HotkeyListener

        self._latest_rms: float = 0.0
        self._engine = ASREngine()
        self._recorder = Recorder(rms_callback=self._on_rms)
        self._listener = HotkeyListener(
            keycode=self._config.hotkey_keycode,
            is_modifier=self._config.hotkey_is_modifier,
        )

        self._recording = False
        self._transcribing = False
        self._model_ready = False
        self._was_pressed = False
        self._loading_cancelled = False  # Cancel flag for async model loads
        self._last_transcription: str = ""  # For Fn+V paste buffer
        self._last_duration: float = 0.0
        self._last_raw_text: str = ""
        self._target_app = None  # NSRunningApplication captured at hotkey press
        # A denied paste repeats on every single dictation until the user fixes
        # the permission, so the dialog is shown once per session. See
        # _on_paste_denied.
        self._paste_denied_shown = False

        # VLM context extraction
        from keysay.llm.context_extractor import ContextExtractor
        self._extractor = ContextExtractor()
        self._vlm_ready = False
        self._vlm_context_words: list[str] = []
        self._vlm_done = threading.Event()
        self._vlm_done.set()  # initially "done" (nothing pending)
        self._screenshot_path: str | None = None

        # Correction model (fine-tuned, separate from VLM)
        from keysay.llm.corrector import Corrector
        self._corrector = Corrector()
        self._corrector_ready = False

        # GPU lock — prevent concurrent MLX operations (Metal crashes)
        self._gpu_lock = threading.Lock()

        # Auto-learn: at most one watcher alive at a time (see _cancel_autolearn)
        self._autolearn_watcher = None
        self._wire_autolearn_diagnostics()
        # The rule currently counting down on the pill: (find, replace, app).
        # It is only written to the config when the countdown expires, so this
        # is the whole of the feature's pending state.
        self._pending_rule: tuple[str, str, str] | None = None

        # What startup is doing, surfaced in the pill tooltip. A first run
        # downloads several GB and then loads it; without this the pill said
        # "loading" for minutes and said the same thing after a hard failure.
        from keysay.startup_progress import StartupProgress
        self._progress = StartupProgress()
        self._progress.define("asr", "Speech recognition")
        if self._config.correction_preset != "none":
            self._progress.define("corrector", "Message cleanup")
        if self._config.vlm_enabled:
            self._progress.define("vlm", "Screen context")

        # UI
        from keysay.ui.pill import FloatingPill
        from keysay.ui.tray import TrayIcon

        self._pill = FloatingPill()
        self._pill.set_startup_progress(self._progress)
        self._tray = TrayIcon(active=self._config.active)

        # Single poll timer: hotkey transitions + RMS forwarding (60fps)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(16)
        self._poll_timer.timeout.connect(self._poll_tick)

        # Signals for background → main thread
        self._sig_model_loaded.connect(self._on_model_loaded)
        self._sig_model_error.connect(self._on_model_error)
        self._sig_transcription_done.connect(self._on_transcription_done)
        self._sig_transcription_error.connect(self._on_transcription_error)
        self._sig_vlm_loaded.connect(self._on_vlm_loaded)
        self._sig_vlm_error.connect(self._on_vlm_error)
        self._sig_corrector_loaded.connect(self._on_corrector_loaded)
        self._sig_corrector_error.connect(self._on_corrector_error)
        self._sig_download_started.connect(self._on_download_started)
        self._sig_autolearn_rules.connect(self._on_autolearn_rules)

        # UI signals
        self._tray.open_settings.connect(self._show_settings)
        self._tray.toggle_active.connect(self._set_active)
        self._tray.quit_app.connect(self._quit)
        self._pill.settings_requested.connect(self._show_settings)
        self._pill.learn_expired.connect(self._on_learn_expired)
        self._pill.learn_cancelled.connect(self._on_learn_cancelled)

    def _dbg(self, msg: str):
        """Write directly to a debug log file (bypasses logging framework)."""
        import os, time
        path = os.path.expanduser("~/Library/Application Support/keysay/debug.log")
        with open(path, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
            f.flush()

    def _wire_autolearn_diagnostics(self):
        """Send keysay.autolearn's diagnostics to the log that reaches disk.

        keysay/autolearn/* reports through logger.debug, and the packaged .app
        is never launched with --verbose, so __main__ installs no FileHandler
        and every one of those lines was dropped. The watcher therefore ran
        completely blind: a dictation that learned nothing left no evidence of
        which step declined, and the first phase of real usage produced a
        journal that did not exist.

        A sink handed down rather than an import in the other direction: nothing
        in keysay.autolearn may import app.py or PyQt6 (the watcher thread calls
        into it, and touching Qt off the main thread segfaulted the app).

        Both outcomes are written to debug.log rather than reported through
        logger: a log holding "autolearn: watching Slack" (written by _dbg
        directly) and no "[autolearn]" line at all would otherwise be ambiguous
        between "the wiring failed" and "the watcher never said anything", and
        logger.debug is precisely the channel this method exists because the
        packaged app discards.
        """
        try:
            from keysay.autolearn.diag import set_sink

            set_sink(self._dbg)
            note = "autolearn: diagnostics wired to debug.log"
        except Exception as exc:
            logger.debug("Auto-learn diagnostics not wired: %s", exc)
            note = f"autolearn: diagnostics NOT wired ({type(exc).__name__})"
        try:
            # _dbg is the writer under discussion, so it cannot be trusted to
            # report its own failure — and startup must not die over a log line.
            self._dbg(note)
        except Exception:
            pass

    def run(self) -> int:
        self._dbg("=== keysay starting ===")
        from keysay.ui.permissions_dialog import check_and_prompt
        if not check_and_prompt():
            return 0

        # Always start active — avoids getting stuck with no UI after a crash
        if not self._config.active:
            self._config.active = True
            self._config.save()
            self._tray.set_active(True)

        self._dbg(f"active={self._config.active}, dynamic={self._config.dynamic_loading}")
        if self._config.active:
            self._pill.restore_position(self._config.pill_x, self._config.pill_y)
            self._pill.show()
            self._listener.start()
            self._dbg("listener started")
            self._poll_timer.start()

            if self._config.dynamic_loading:
                # Don't preload — models load on first hotkey press
                self._pill.set_state("idle")
                self._dbg("dynamic loading — models will load on first press")
            else:
                self._pill.set_state("loading")
                self._dbg("starting model load threads")
                self._load_model_async()
                if self._config.vlm_enabled or self._config.correction_preset != "none":
                    self._load_vlm_and_corrector_async()
                self._dbg("model load threads started")

        self._tray.show()

        logger.info("keysay running. Hotkey: %s", self._config.hotkey_name)
        return self._app.exec()

    # ------------------------------------------------------------------
    # Poll tick — runs on main thread at 60fps
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _poll_tick(self):
        pressed = self._listener.pressed

        # Detect Fn+V — paste from keysay's internal buffer
        if self._listener.fn_v_pressed:
            self._listener.fn_v_pressed = False
            self._handle_fn_v()

        # Detect transitions
        if pressed and not self._was_pressed:
            self._handle_press()
        elif not pressed and self._was_pressed:
            self._handle_release()
        self._was_pressed = pressed

        # Forward RMS to waveform while recording
        if self._recording:
            self._pill.update_waveform(self._latest_rms)

    # ------------------------------------------------------------------
    # RMS callback (audio thread — just store, no Qt calls)
    # ------------------------------------------------------------------

    def _on_rms(self, level: float):
        self._latest_rms = level

    # ------------------------------------------------------------------
    # ASR model loading
    # ------------------------------------------------------------------

    def _estimated_bytes(self, model_id: str) -> int:
        """Rough download size, from the RAM estimates already in config.

        Only used to give the progress bar a denominator; the HF API does not
        expose a cheap total up front, and a slightly-wrong denominator still
        beats an unbounded spinner.
        """
        from keysay.config import (ASR_RAM_ESTIMATES, CORRECTION_RAM_ESTIMATE,
                                    VLM_MODELS)
        vlm_ram = {mid: ram for mid, _label, ram in VLM_MODELS}
        gb = (ASR_RAM_ESTIMATES.get(model_id)
              or vlm_ram.get(model_id)
              or CORRECTION_RAM_ESTIMATE)
        return int(gb * 1e9)

    def _watch_download(self, model_id: str, key: str):
        """Poll the HuggingFace cache directory and report bytes downloaded.

        huggingface_hub offers no callback we can hook from here, so the size on
        disk is the honest signal — it is what the user is actually waiting for.
        """
        import os, threading as _t
        from keysay.startup_progress import State

        def _poll():
            repo_dir = os.path.expanduser(
                "~/.cache/huggingface/hub/models--" + model_id.replace("/", "--"))
            while not self._loading_cancelled:
                cur = self._progress.current
                if cur is None or cur.key != key or cur.state is not State.DOWNLOADING:
                    return
                total = 0
                for root, _d, files in os.walk(repo_dir):
                    for f in files:
                        try:
                            total += os.path.getsize(os.path.join(root, f))
                        except OSError:
                            pass
                self._progress.update(key, bytes_done=total)
                _t.Event().wait(1.0)

        _t.Thread(target=_poll, daemon=True, name=f"dl-watch-{key}").start()

    def _load_model_async(self):
        self._model_ready = False
        self._loading_cancelled = False
        if self._pill.isVisible() and not self._recording:
            self._pill.set_state("loading")

        model_id = self._config.model_id

        def _load():
            from keysay.startup_progress import State
            try:
                self._dbg("ASR load thread started")
                from keysay.models import is_model_cached
                cached = is_model_cached(model_id)
                if not cached:
                    self._sig_download_started.emit(model_id)
                    self._progress.update("asr", state=State.DOWNLOADING,
                                          bytes_total=self._estimated_bytes(model_id))
                    self._watch_download(model_id, "asr")
                else:
                    self._progress.update("asr", state=State.LOADING)
                if self._loading_cancelled:
                    return
                self._progress.update("asr", state=State.LOADING)
                self._engine.load_model(model_id)
                if self._loading_cancelled:
                    return
                self._dbg("ASR model loaded OK")
                self._progress.update("asr", state=State.READY)
                self._sig_model_loaded.emit()
            except Exception as exc:
                from keysay.startup_progress import State as _S
                self._progress.update("asr", state=_S.FAILED, error=str(exc)[:80])
                if self._loading_cancelled:
                    return
                self._dbg(f"ASR load FAILED: {exc}")
                logger.error("Failed to load ASR model: %s", exc, exc_info=True)
                self._sig_model_error.emit(str(exc))

        threading.Thread(target=_load, daemon=True).start()

    @pyqtSlot()
    def _on_model_loaded(self):
        self._model_ready = True
        logger.info("ASR model ready.")
        if self._recording:
            # Don't change pill state — stay in "recording"
            return
        if self._pill.isVisible() and self._pill._state in ("loading", "not_ready"):
            self._pill.set_state("idle")

    @pyqtSlot(str)
    def _on_model_error(self, msg: str):
        self._model_ready = False
        logger.error("ASR model load failed: %s", msg)

    # ------------------------------------------------------------------
    # VLM loading
    # ------------------------------------------------------------------

    def _load_vlm_and_corrector_async(self):
        """Load VLM and corrector sequentially in one thread to avoid import deadlock."""
        self._vlm_ready = False
        self._corrector_ready = False

        def _load_both():
            if self._loading_cancelled:
                return
            from keysay.models import is_model_cached

            if self._config.vlm_enabled:
                try:
                    if not is_model_cached(self._config.vlm_model):
                        self._sig_download_started.emit(self._config.vlm_model)
                    if self._loading_cancelled:
                        return
                    self._extractor.load_model(self._config.vlm_model)
                    if not self._loading_cancelled:
                        self._sig_vlm_loaded.emit()
                except Exception as exc:
                    if not self._loading_cancelled:
                        logger.error("Failed to load VLM: %s", exc)
                        self._sig_vlm_error.emit(str(exc))

            if self._loading_cancelled:
                return

            if self._config.correction_preset != "none":
                try:
                    from keysay.startup_progress import State
                    from keysay.llm.presets import preset_model
                    _cm = preset_model(self._config.correction_preset,
                                       self._config.correction_model)
                    if not is_model_cached(_cm):
                        self._sig_download_started.emit(_cm)
                        self._progress.update("corrector", state=State.DOWNLOADING,
                                              bytes_total=self._estimated_bytes(_cm))
                        self._watch_download(_cm, "corrector")
                    else:
                        self._progress.update("corrector", state=State.LOADING)
                    if self._loading_cancelled:
                        return
                    from keysay.llm.presets import preset_model
                    self._corrector.load_model(preset_model(
                        self._config.correction_preset, self._config.correction_model))
                    if not self._loading_cancelled:
                        from keysay.startup_progress import State as _S
                        self._progress.update("corrector", state=_S.READY)
                        self._sig_corrector_loaded.emit()
                except Exception as exc:
                    if not self._loading_cancelled:
                        logger.error("Failed to load corrector: %s", exc)
                        from keysay.startup_progress import State as _S
                        self._progress.update("corrector", state=_S.FAILED,
                                              error=str(exc)[:80])
                        self._sig_corrector_error.emit(str(exc))

        threading.Thread(target=_load_both, daemon=True).start()

    def _load_vlm_async(self):
        self._vlm_ready = False
        vlm_model = self._config.vlm_model

        def _load():
            try:
                from keysay.models import is_model_cached
                if not is_model_cached(vlm_model):
                    self._sig_download_started.emit(vlm_model)
                self._extractor.load_model(vlm_model)
                self._sig_vlm_loaded.emit()
            except Exception as exc:
                logger.error("Failed to load VLM: %s", exc)
                self._sig_vlm_error.emit(str(exc))

        threading.Thread(target=_load, daemon=True).start()

    @pyqtSlot()
    def _on_vlm_loaded(self):
        self._vlm_ready = True
        logger.info("VLM ready.")

    @pyqtSlot(str)
    def _on_vlm_error(self, msg: str):
        self._vlm_ready = False
        logger.error("VLM load failed: %s", msg)

    # ------------------------------------------------------------------
    # Corrector loading
    # ------------------------------------------------------------------

    def _load_corrector_async(self):
        self._corrector_ready = False
        from keysay.llm.presets import preset_model
        correction_model = preset_model(self._config.correction_preset,
                                        self._config.correction_model)

        def _load():
            try:
                from keysay.models import is_model_cached
                if not is_model_cached(correction_model):
                    self._sig_download_started.emit(correction_model)
                self._corrector.load_model(correction_model)
                self._sig_corrector_loaded.emit()
            except Exception as exc:
                logger.error("Failed to load corrector: %s", exc)
                self._sig_corrector_error.emit(str(exc))

        threading.Thread(target=_load, daemon=True).start()

    @pyqtSlot()
    def _on_corrector_loaded(self):
        self._corrector_ready = True
        logger.info("Corrector ready.")

    @pyqtSlot(str)
    def _on_corrector_error(self, msg: str):
        self._corrector_ready = False
        logger.error("Corrector load failed: %s", msg)

    # ------------------------------------------------------------------
    # Press / Release handlers (main thread, no races)
    # ------------------------------------------------------------------

    def _handle_fn_v(self):
        """Paste last transcription via Fn+V without overwriting clipboard permanently."""
        if not self._last_transcription:
            return
        self._dbg(f"Fn+V: pasting '{self._last_transcription[:40]}'")
        from keysay.paste.paster import ax_trusted, paste_from_buffer
        import threading
        text = self._last_transcription

        def _do_paste():
            paste_from_buffer(text)

        threading.Thread(target=_do_paste, daemon=True).start()
        # The paste runs on a thread, so its status arrives too late to caption
        # the pill. Trust is the only thing that decides between the two
        # outcomes and it is readable here on the main thread — asking now
        # cannot disagree with the thread's own check a millisecond later.
        if ax_trusted():
            self._pill.show_notification("Pasted")
        else:
            self._on_paste_denied()

    def _handle_press(self):
        self._dbg(f"PRESS: recording={self._recording}, model_ready={self._model_ready}, dynamic={self._config.dynamic_loading}")
        if self._recording:
            return

        # A new dictation ends the previous one's learning window: whatever the
        # user is about to do belongs to the new paste, not the old one. Any
        # rule still counting down on the pill goes with it — the user is
        # dictating, not reading a countdown, so it cannot be taken as consent.
        self._cancel_autolearn()
        self._discard_pending_rule()

        # Capture the frontmost app BEFORE we do anything — this is where
        # the transcribed text will be pasted after recording.
        try:
            from AppKit import NSWorkspace
            self._target_app = NSWorkspace.sharedWorkspace().frontmostApplication()
            self._dbg(f"Target app: {self._target_app.localizedName()} (pid={self._target_app.processIdentifier()})")
        except Exception:
            self._target_app = None

        if not self._model_ready and not self._config.dynamic_loading:
            self._pill.set_state("not_ready")
            return

        # If VLM is enabled and ready, take screenshot + start extraction in parallel
        if self._config.vlm_enabled and self._vlm_ready:
            try:
                from keysay.screenshot import capture_screen
                self._screenshot_path = capture_screen()
                self._vlm_done = threading.Event()
                threading.Thread(
                    target=self._extract_context,
                    args=(self._screenshot_path,),
                    daemon=True,
                ).start()
            except Exception as exc:
                logger.error("Screenshot failed: %s", exc)
                self._vlm_done.set()
        else:
            self._vlm_done.set()

        self._recording = True  # flag set early to prevent re-entry

        if self._config.dynamic_loading and not self._model_ready:
            # Dynamic loading: show loading indicator, start models, delay recording 300ms
            self._pill.set_state("loading")
            self._load_model_async()
            if self._config.vlm_enabled or self._config.correction_preset != "none":
                self._load_vlm_and_corrector_async()
            QTimer.singleShot(300, self._start_recording)
        else:
            # Models already loaded — start recording immediately
            self._start_recording()

    def _start_recording(self):
        """Actually start the audio stream."""
        if not self._recording:
            return
        self._latest_rms = 0.0
        try:
            mic = self._config.mic_device if self._config.mic_device >= 0 else None
            self._recorder.start(device=mic)
            self._pill.set_state("recording")
        except Exception as exc:
            logger.error("Failed to start recording: %s", exc)
            self._recording = False
            self._pill.set_state("idle")

    def _extract_context(self, screenshot_path: str):
        """Run VLM context extraction in background (parallel with recording)."""
        try:
            with self._gpu_lock:
                words = self._extractor.extract_context(screenshot_path)
            self._vlm_context_words = words
            logger.info("VLM context: %s", words)
        except Exception as exc:
            logger.error("VLM extraction error: %s", exc)
            self._vlm_context_words = []
        finally:
            self._vlm_done.set()
            # Clean up screenshot
            try:
                os.unlink(screenshot_path)
            except OSError:
                pass

    def _handle_release(self):
        self._dbg(f"RELEASE: recording={self._recording}")
        if not self._recording:
            return
        # Keep recording for 500ms after key release to capture trailing speech
        QTimer.singleShot(500, self._finish_recording)

    def _finish_recording(self):
        self._dbg(f"FINISH_RECORDING: recording={self._recording}")
        if not self._recording:
            return
        self._recording = False

        try:
            audio = self._recorder.stop()
        except Exception as exc:
            logger.error("Failed to stop recording: %s", exc)
            self._pill.set_state("idle")
            return

        if audio.size == 0:
            self._pill.set_state("idle")
            return

        duration = audio.size / 16_000
        self._last_duration = duration
        logger.info("Recorded %.1fs of audio.", duration)

        if self._transcribing:
            logger.warning("ASR busy — dropping recording.")
            self._pill.set_state("idle")
            return

        self._transcribing = True
        self._pill.set_state("processing")

        language = self._config.language_for_asr
        manual_context = self._config.context_for_asr
        vlm_done_event = self._vlm_done
        correction_preset = self._config.correction_preset
        vlm_ready = self._vlm_ready

        dynamic = self._config.dynamic_loading

        def _transcribe_and_paste():
            try:
                self._dbg("TRANSCRIBE thread started")
                # Wait for model to load if dynamic loading
                if dynamic:
                    for _ in range(300):  # up to 30s
                        if self._model_ready:
                            break
                        import time
                        time.sleep(0.1)

                # Wait for VLM context extraction if it's still running
                vlm_done_event.wait(timeout=15)

                # Merge manual + VLM context words
                all_context_parts = []
                if manual_context:
                    all_context_parts.append(manual_context)
                if self._vlm_context_words:
                    all_context_parts.append(" ".join(self._vlm_context_words))
                context = " ".join(all_context_parts) if all_context_parts else None

                self._dbg(f"TRANSCRIBE: waiting for GPU lock (vlm_done={vlm_done_event.is_set()})")
                with self._gpu_lock:
                    self._dbg("TRANSCRIBE: got GPU lock, transcribing...")
                    text = self._engine.transcribe(
                        audio, language=language, context=context,
                    )
                self._dbg(f"TRANSCRIBE result: '{text[:80] if text else '(empty)'}...'")
                if text.strip():
                    self._last_raw_text = text
                    text = self._config.apply_replacements(text)

                    # Post-processing correction if preset selected
                    if (correction_preset != "none"
                            and self._corrector_ready
                            and self._corrector.is_loaded):
                        from keysay.llm.presets import CORRECTION_PRESETS
                        preset = CORRECTION_PRESETS.get(correction_preset)
                        if preset:
                            system_prompt = self._config.custom_prompts.get(
                                correction_preset, preset["system"]
                            )
                            logger.info("Correcting with preset: %s", correction_preset)
                            # Presets are not all prompt variations on one model:
                            # concise_message has its own fine-tune. Load the
                            # right weights before generating.
                            from keysay.llm.presets import preset_model
                            want = preset_model(correction_preset,
                                                self._config.correction_model)
                            if self._corrector._model_id != want:
                                logger.info("Switching correction model to %s", want)
                                with self._gpu_lock:
                                    self._corrector.load_model(want)
                            deletion_only = preset.get("deletion_only", False)
                            before = text
                            # The regex gate skips the model when no filler or
                            # correction cue is present. It looked lossless on
                            # cue-only synthetic data (100% recall) but reaches
                            # just 90% on realistic input, because false starts
                            # like "acabo de tomar pulsar el botón" carry no cue
                            # any regex can match. Skipping ~22% of calls saves
                            # ~185 ms each — a fraction of the ASR pass — while
                            # letting 1 in 10 disfluencies through uncorrected.
                            # The corrector now leaves 98.7% of clean text
                            # untouched anyway, so running it always costs
                            # little and protects more. Opt in via config.
                            use_gate = getattr(self._config, "correction_gate", False)
                            gated = deletion_only and use_gate and not needs_correction(text)
                            with self._gpu_lock:
                                text = self._corrector.correct(
                                    text, system_prompt,
                                    skip_if_clean=deletion_only and use_gate,
                                )
                            logger.info("Corrected: %s", text)

                            # Capture the pair for retraining. Only meaningful
                            # for deletion-style presets — the rewriting ones
                            # produce a different task's labels.
                            if deletion_only:
                                try:
                                    from keysay.history import append_correction_pair
                                    append_correction_pair(
                                        before, text, gated,
                                        self._config.correction_model,
                                    )
                                except Exception as exc:
                                    logger.debug("Pair capture failed: %s", exc)

                self._dbg(f"TRANSCRIBE: emitting done signal, text='{text[:80] if text else ''}'")
                self._sig_transcription_done.emit(text)
            except Exception as exc:
                self._dbg(f"TRANSCRIBE FAILED: {exc}")
                self._sig_transcription_error.emit(str(exc))

        threading.Thread(target=_transcribe_and_paste, daemon=True).start()

    # ------------------------------------------------------------------
    # Transcription results (main thread via signals)
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_download_started(self, model_id: str):
        logger.info("Downloading model: %s", model_id)
        self._pill.set_loading_text("Downloading...")

    @pyqtSlot(str)
    def _on_transcription_done(self, text: str):
        self._transcribing = False

        if text.strip():
            logger.info("Transcribed: %s", text)

            # Record to history
            try:
                from keysay.history import add_entry
                add_entry(
                    text=text,
                    duration_s=self._last_duration,
                    model=self._config.model_id,
                    raw_text=self._last_raw_text if self._last_raw_text != text else "",
                )
                self._sig_history_updated.emit()
            except Exception as exc:
                logger.debug("Failed to save history: %s", exc)

            self._last_transcription = text

            from keysay.paste.paster import paste_text
            target_name = self._target_app.localizedName() if self._target_app else "none"
            self._dbg(f"PASTE: target={target_name}, text='{text[:40]}'")
            status = paste_text(
                text,
                clipboard_fallback=self._config.clipboard_fallback,
                preserve_clipboard=self._config.preserve_clipboard,
                target_app=self._target_app,
            )
            self._dbg(f"PASTE result: {status}")
            if status == "no_permission":
                self._on_paste_denied()
            elif status == "clipboard" and self._config.preserve_clipboard:
                logger.info("Stored for Fn+V paste.")
                self._pill.show_notification("Fn+V to paste")
            elif status == "clipboard":
                logger.info("Copied to clipboard (no text field).")
                self._pill.show_notification("Copied to clipboard")
            else:
                logger.info("Pasted.")
                self._pill.set_state("idle")

            self._start_autolearn_watcher()
        else:
            logger.info("No speech detected.")
            self._pill.set_state("idle")

        if self._config.dynamic_loading:
            self._unload_all_models()

    @pyqtSlot(str)
    def _on_transcription_error(self, msg: str):
        self._transcribing = False
        self._pill.set_state("idle")
        logger.error("Transcription error: %s", msg)

        if self._config.dynamic_loading:
            self._unload_all_models()

    # ------------------------------------------------------------------
    # Paste denied (Accessibility trust lost)
    # ------------------------------------------------------------------

    def _on_paste_denied(self):
        """Nothing was inserted: this process is not trusted for Accessibility.

        macOS reports that nowhere — the synthetic Cmd+V is discarded by the
        window server with no error — so before this existed the app logged
        "PASTE result: pasted" and showed its success state while every
        dictation only ever reached the clipboard.

        The pill gets the actionable half (the text IS on the clipboard, so
        Cmd+V still works by hand) and the log gets the reason, because the fix
        is not the obvious one: the Accessibility toggle is usually already ON.
        A grant is bound to the code signature it was added with, so a rebuilt
        or replaced bundle leaves a stale entry that looks enabled and is not
        honoured. It has to be removed with − and added again with +.
        """
        # "Use Cmd+V" measures 81 px in the pill's 11 px font, against 84 px of
        # usable width in the notify capsule — anything longer is clipped
        # mid-word (see short_line() in startup_progress.py for the same trap).
        self._pill.show_notification("Use Cmd+V")
        if self._paste_denied_shown:
            # Every later dictation still fails, and still says so on the pill,
            # but one dialog per dictation would be worse than the bug.
            return
        self._paste_denied_shown = True
        self._dbg("PASTE denied: process is not Accessibility-trusted")
        logger.error(
            "Paste blocked: keysay is not trusted for Accessibility, so macOS "
            "silently dropped the paste keystroke. The text is on the "
            "clipboard. Fix: System Settings > Privacy & Security > "
            "Accessibility, REMOVE keysay with the − button, add it again with "
            "+, then restart keysay. Turning the existing switch on is not "
            "enough — a stale entry points at the previous code signature."
        )
        # Let the current slot finish before a modal dialog takes over the
        # event loop: this runs inside the transcription-done handler, which
        # still has the auto-learn watcher to start.
        QTimer.singleShot(0, self._show_accessibility_dialog)

    def _show_accessibility_dialog(self):
        """Reuse the startup permissions dialog — it already says the right thing.

        Its accessibility card carries the remove-and-re-add hint for bundled
        builds and the which-binary hint when running from source, polls trust
        live, and offers "Quit & Reopen" — which is required either way, since
        macOS only reads a process's TCC grants at launch.
        """
        try:
            from keysay.ui.permissions_dialog import (
                PermissionsDialog, _is_bundled_app,
            )

            dialog = PermissionsDialog(["accessibility"], bundled=_is_bundled_app())
            dialog.exec()
        except Exception as exc:
            logger.error("Could not show the permissions dialog: %s", exc)

    # ------------------------------------------------------------------
    # Auto-learn
    # ------------------------------------------------------------------

    def _start_autolearn_watcher(self):
        """Watch the text we just pasted for a correction, if we may.

        There is nothing to watch unless the paste landed somewhere readable —
        paster only records a capture for a real text field that is not a
        password field or the Google Docs canvas.
        """
        if not getattr(self._config, "autolearn_enabled", True):
            self._dbg("autolearn: off in settings")
            return
        try:
            from keysay.paste.paster import get_last_capture

            capture = get_last_capture()
            if capture is None:
                # ax.capture already said which of its gates declined.
                self._dbg("autolearn: no capture — not watching")
                return

            from keysay.autolearn.ax import make_reader
            from keysay.autolearn.watcher import EditWatcher

            self._cancel_autolearn()
            app_name = capture.app_name

            def _on_rules(rules):
                # Runs on the watcher thread. Emitting a signal is the only Qt
                # call that is legal here; everything else waits for the slot.
                self._sig_autolearn_rules.emit(
                    [[find, replace] for find, replace in rules], app_name
                )

            watcher = EditWatcher(
                pasted_text=capture.pasted_text,
                reader=make_reader(capture),
                on_rules=_on_rules,
            )
            self._autolearn_watcher = watcher
            watcher.start()
            self._dbg(f"autolearn: watching {app_name}")
        except Exception as exc:
            logger.debug("Auto-learn watcher not started: %s", exc)
            self._dbg(f"autolearn: watcher not started ({type(exc).__name__})")

    def _cancel_autolearn(self):
        """Drop the current learning window. Safe to call when there is none."""
        watcher = self._autolearn_watcher
        self._autolearn_watcher = None
        if watcher is not None:
            watcher.cancel()

    def _journal_autolearn(self, app_name: str, rule, decision: str):
        """Record what auto-learning decided. Never raises — it is diagnostics.

        The journal keeps the app name, the rule pair and the outcome, and
        nothing else; see autolearn/journal.py for why that list is exactly
        this short.

        Both outcomes are reported through _dbg. The symptom this whole phase
        exists to explain is "autolearn.jsonl does not exist at all", so a
        write that was attempted and failed has to look different in the log
        from a write that was never reached — journal.py swallows its own
        errors, and logger.debug is discarded by the packaged app.
        """
        try:
            from keysay.autolearn.journal import append_decision

            append_decision(app=app_name, rules=[rule], decision=decision)
            self._dbg(f"autolearn: journalled {decision} for {app_name}")
        except Exception as exc:
            logger.debug("Auto-learn journal failed: %s", exc)
            self._dbg(f"autolearn: journal FAILED ({type(exc).__name__})")

    @pyqtSlot(list, str)
    def _on_autolearn_rules(self, rules: list, app_name: str):
        """Main thread. Offer the rule on the pill; save nothing yet.

        Only the first rule is surfaced — one edit teaches one thing, and a
        single caption with a single cancel target is the only thing a 30 px
        capsule can ask about honestly.
        """
        self._autolearn_watcher = None
        if not rules:
            self._dbg("autolearn: slot reached with no rules")
            return
        find, replace = rules[0][0], rules[0][1]
        # Counts, not the pair: the watcher's "reason=fired" line is the last
        # thing the log used to say, so the hop from the watcher thread to this
        # slot was invisible — and it crosses a Qt signal, which is exactly the
        # kind of step that can silently not happen.
        self._dbg(f"autolearn: rules offered n={len(rules)} app={app_name}")
        logger.info("Auto-learn detected rule in %s: %r → %r", app_name, find, replace)
        self._journal_autolearn(app_name, (find, replace), "detected")
        self._pending_rule = (find, replace, app_name)
        self._pill.show_learned(find, replace)

    @pyqtSlot()
    def _on_learn_expired(self):
        """The countdown ran out: silence is consent, so the rule is saved."""
        pending = self._pending_rule
        self._pending_rule = None
        if pending is None:
            return
        find, replace, app_name = pending
        try:
            from keysay.autolearn.commit import commit_rule

            self._config = commit_rule(self._config, find, replace)
            self._config.save()
        except Exception as exc:
            logger.error("Auto-learn commit failed: %s", exc)
            return
        logger.info("Auto-learn saved %r → %r", find, replace)
        self._journal_autolearn(app_name, (find, replace), "saved")
        self._sig_learned_committed.emit(
            [list(p) for p in self._config.learned_replacements],
            list(self._config.context_words),
        )

    @pyqtSlot()
    def _on_learn_cancelled(self):
        """The user clicked the pill during the countdown: drop the rule."""
        pending = self._pending_rule
        self._pending_rule = None
        if pending is None:
            return
        logger.info("Auto-learn cancelled %r → %r", pending[0], pending[1])
        self._journal_autolearn(pending[2], (pending[0], pending[1]), "cancelled")

    def _discard_pending_rule(self):
        """Forget a rule still on the pill without saving or cancelling it.

        Distinct from a cancel: the user never answered, so the journal records
        that the offer was withdrawn rather than refused.
        """
        pending = self._pending_rule
        self._pending_rule = None
        self._pill.interrupt_learned()
        if pending is not None:
            self._journal_autolearn(
                pending[2], (pending[0], pending[1]), "discarded"
            )

    # ------------------------------------------------------------------
    # Model unloading
    # ------------------------------------------------------------------

    def _unload_all_models(self):
        """Unload all models and free GPU memory."""
        self._engine.unload_model()
        self._model_ready = False
        if self._extractor.is_loaded:
            self._extractor.unload_model()
            self._vlm_ready = False
        if self._corrector.is_loaded:
            self._corrector.unload_model()
            self._corrector_ready = False
        try:
            import gc
            gc.collect()
            import mlx.core as mx
            mx.metal.clear_cache()
        except Exception:
            pass
        logger.info("Models unloaded.")

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _show_settings(self):
        from keysay.ui.settings_window import SettingsWindow
        models_loaded = {
            "asr": self._model_ready,
            "vlm": self._vlm_ready,
            "corrector": self._corrector_ready,
        }
        dialog = SettingsWindow(self._config, models_loaded=models_loaded)
        dialog.settings_changed.connect(self._apply_settings)
        dialog.quit_requested.connect(self._quit)
        self._sig_history_updated.connect(dialog.refresh_history)
        self._sig_learned_committed.connect(dialog.refresh_learned)
        dialog.exec()
        self._sig_history_updated.disconnect(dialog.refresh_history)
        self._sig_learned_committed.disconnect(dialog.refresh_learned)
        # Re-assert pill window level after dialog closes
        if self._pill.isVisible() and hasattr(self._pill, '_ns_window') and self._pill._ns_window:
            try:
                from AppKit import NSStatusWindowLevel
                self._pill._ns_window.setLevel_(NSStatusWindowLevel)
            except Exception:
                pass

    @pyqtSlot(Config)
    def _apply_settings(self, new_config: Config):
        old = self._config
        self._config = new_config
        new_config.save()

        if (new_config.hotkey_keycode != old.hotkey_keycode
                or new_config.hotkey_is_modifier != old.hotkey_is_modifier):
            self._listener.update_keycode(
                new_config.hotkey_keycode,
                new_config.hotkey_is_modifier,
            )

        if new_config.active != old.active:
            self._set_active(new_config.active)

        # Skip model loading/unloading when dynamic loading is on
        # (models load on hotkey press, unload after transcription)
        if not new_config.dynamic_loading:
            if new_config.model_id != old.model_id:
                self._load_model_async()

            # VLM model handling
            if new_config.vlm_enabled:
                if new_config.vlm_model != old.vlm_model or not self._extractor.is_loaded:
                    self._load_vlm_async()
            elif not new_config.vlm_enabled and self._extractor.is_loaded:
                self._extractor.unload_model()
                self._vlm_ready = False

            # Corrector handling
            if new_config.correction_preset != "none":
                if not self._corrector.is_loaded:
                    self._load_corrector_async()
            elif new_config.correction_preset == "none" and self._corrector.is_loaded:
                self._corrector.unload_model()
                self._corrector_ready = False
        elif old.dynamic_loading != new_config.dynamic_loading:
            # Just switched to dynamic loading — unload everything
            if new_config.dynamic_loading:
                self._unload_all_models()

        logger.info("Settings applied.")

    def _set_active(self, active: bool):
        self._config.active = active
        self._config.save()
        self._tray.set_active(active)

        if active:
            self._listener.start()
            self._poll_timer.start()
            self._pill.restore_position(self._config.pill_x, self._config.pill_y)
            self._pill.show()
            if self._config.dynamic_loading:
                self._pill.set_state("idle")
            else:
                self._pill.set_state("loading")
                self._load_model_async()
                if self._config.vlm_enabled or self._config.correction_preset != "none":
                    self._load_vlm_and_corrector_async()
        else:
            self._loading_cancelled = True  # Stop any in-flight model loads
            self._cancel_autolearn()
            # The pill is about to be hidden; a countdown nobody can see must
            # not go on to save a rule behind the user's back.
            self._discard_pending_rule()
            self._config.pill_x, self._config.pill_y = self._pill.save_position()
            self._config.save()
            self._poll_timer.stop()
            self._listener.stop()
            self._pill.hide()
            self._recording = False
            try:
                self._unload_all_models()
            except Exception as exc:
                logger.warning("Error during model unload: %s", exc)

    def _quit(self):
        self._poll_timer.stop()
        self._cancel_autolearn()
        if self._pill.isVisible():
            self._config.pill_x, self._config.pill_y = self._pill.save_position()
            self._config.save()
        self._listener.stop()
        self._engine.unload_model()
        self._extractor.unload_model()
        self._corrector.unload_model()
        self._app.quit()
