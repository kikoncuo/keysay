"""Entry point for keysay.

Usage:
    python -m keysay               # GUI mode (default)
    python -m keysay --no-gui      # Terminal-only mode
    python -m keysay [--model MODEL_ID] [--language LANG] [--context WORDS]
"""

import argparse
import logging
import sys
import threading

from keysay.config import Config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="keysay",
        description="Press-to-dictate using Qwen3-ASR on macOS.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run in terminal-only mode (no floating pill or tray icon).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="HuggingFace model ID (default: from config or Qwen/Qwen3-ASR-1.7B)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help='Language for ASR (e.g. "English"). Default: auto-detect.',
    )
    parser.add_argument(
        "--context",
        default=None,
        help="Context/hint words for ASR (space-separated).",
    )
    parser.add_argument(
        "--hotkey-keycode",
        type=int,
        default=None,
        help="Virtual keycode for the hotkey (default: 61 = Right Option).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    log_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log_level = logging.DEBUG if args.verbose else logging.INFO

    # Console handler
    console_h = logging.StreamHandler(sys.stderr)
    console_h.setFormatter(log_fmt)
    logging.root.addHandler(console_h)
    logging.root.setLevel(log_level)

    # File handler (always enabled when verbose) — survives PyInstaller's stderr redirect
    if args.verbose:
        import os
        log_dir = os.path.expanduser("~/Library/Application Support/keysay")
        os.makedirs(log_dir, exist_ok=True)
        file_h = logging.FileHandler(os.path.join(log_dir, "keysay.log"), mode="w")
        file_h.setFormatter(log_fmt)
        logging.root.addHandler(file_h)
    logger = logging.getLogger("keysay")

    # -- GUI mode (default) -------------------------------------------------
    if not args.no_gui:
        import atexit, signal, os

        from keysay import relaunch, single_instance

        # One hotkey listener per machine. Two instances each grabbed the
        # hotkey and each pasted, which is how a single dictation landed twice
        # in Slack. See keysay/single_instance.py for why it is an flock.
        lock = None
        if not os.environ.get("KEYSAY_ALLOW_MULTIPLE"):
            lock = single_instance.acquire()
            if lock is None:
                # Exiting without a word looks like a crash to whoever just
                # double-clicked the icon, so hand them the copy that is
                # already running.
                single_instance.activate_running_instance()
                # wait_for_lock_pid, not read_lock_pid: the file can still name
                # a dead pid from a previous run for as long as the winner
                # takes to write its own.
                logger.info("keysay is already running (pid %s).",
                            single_instance.wait_for_lock_pid())
                return
            atexit.register(lock.release)

        # Set by the SIGTERM handler. A handler cannot see the sender (Darwin
        # has no sigwaitinfo, so no si_pid), so this alone cannot tell macOS's
        # "Quit & Reopen" from a plain `kill` — the two conditions below are
        # what keeps an ordinary kill from resurrecting the app.
        _sigterm_received = False
        # Logout, restart and shut down SIGTERM every running app. Coming back
        # from the dead during a shutdown is never what was meant.
        _powering_off = False

        def _note_power_off(_notification=None):
            nonlocal _powering_off
            _powering_off = True

        try:
            from AppKit import NSWorkspace
            # Kept in this frame on purpose: the observer token has to outlive
            # the call or the notification is never delivered.
            _power_off_observer = (
                NSWorkspace.sharedWorkspace().notificationCenter()
                .addObserverForName_object_queue_usingBlock_(
                    "NSWorkspaceWillPowerOffNotification", None, None,
                    lambda note: _note_power_off()))
        except Exception as exc:
            logger.debug("Power-off observer unavailable: %s", exc)

        def _relaunch():
            """Reopen when macOS terminated us for a permission change.

            The reopen itself lives in keysay/relaunch.py — it is shared with
            the dialog's "Quit & Reopen" button and no longer uses `open -n`,
            which is what allowed two instances to be alive at once.

            Everything here is about NOT firing: a SIGTERM is also what a plain
            `kill`, a logout and a shutdown look like, and each of those means
            "stay gone".

            Two discriminators, ORed, because either one alone leaves a hole:
            a session that showed the permissions dialog is one a TCC restart
            is plausible in, but a fully-permitted app never shows it — and
            that is the steady state, in which the user removing keysay from
            Accessibility killed it and left it dead. A grant that is not what
            it was at startup is the change itself, observed rather than
            predicted. See keysay/relaunch.py for what this does and does not
            buy against an ordinary `kill`.
            """
            if not _sigterm_received or _powering_off:
                return
            if os.environ.get("KEYSAY_NO_RELAUNCH"):
                return
            if not (relaunch.reopen_expected() or relaunch.accessibility_changed()):
                return
            relaunch.reopen_after_exit()

        # atexit order against lock.release does not matter: the spawned shell
        # waits for this pid to die, and the kernel drops the flock when it does.
        atexit.register(_relaunch)

        def _handle_term(signum, frame):
            nonlocal _sigterm_received
            _sigterm_received = True
            from PyQt6.QtWidgets import QApplication
            qapp = QApplication.instance()
            if qapp:
                qapp.quit()
            else:
                # SIGTERM before the event loop exists. Without this the signal
                # is swallowed and the process cannot be killed politely at all.
                sys.exit(0)

        signal.signal(signal.SIGTERM, _handle_term)

        from keysay.app import KeysayApp
        app = KeysayApp()
        sys.exit(app.run())

    # -- Terminal mode (--no-gui) -------------------------------------------
    # Same guard as the GUI path: this mode installs a hotkey listener and
    # pastes too, so running it beside the .app produced the same double paste.
    # KEYSAY_ALLOW_MULTIPLE is the escape hatch for developing against a copy
    # that is already running.
    import atexit
    import os

    from keysay import single_instance

    if not os.environ.get("KEYSAY_ALLOW_MULTIPLE"):
        cli_lock = single_instance.acquire()
        if cli_lock is None:
            holder = single_instance.wait_for_lock_pid()
            print(f"keysay is already running"
                  f"{f' (pid {holder})' if holder else ''}. Quit it first, or "
                  f"set KEYSAY_ALLOW_MULTIPLE=1 to run a second copy anyway.")
            return
        atexit.register(cli_lock.release)

    cfg = Config.load()
    if args.model:
        cfg.model_id = args.model
    if args.language:
        cfg.language = args.language
    if args.context:
        cfg.context_words = args.context
    if args.hotkey_keycode is not None:
        cfg.hotkey_keycode = args.hotkey_keycode

    # -- Check accessibility ------------------------------------------------
    # This asked for `_check_accessibility`, which no module ever defined, so
    # --no-gui died with an ImportError right here. Same trust reader the paste
    # path uses, so a warning cannot disagree with what pasting then does.
    from keysay.paste.paster import ax_trusted

    if not ax_trusted():
        logger.warning(
            "Accessibility permission not granted. The hotkey listener may "
            "not work and pasting will be silently dropped. Go to System "
            "Settings > Privacy & Security > Accessibility and add your "
            "terminal / Python."
        )

    # -- Load ASR model -----------------------------------------------------
    from keysay.asr.engine import ASREngine

    engine = ASREngine()
    print(f"Loading model {cfg.model_id}...")
    try:
        engine.load_model(cfg.model_id)
    except Exception as exc:
        logger.error("Failed to load ASR model: %s", exc)
        sys.exit(1)
    print("Model loaded.")

    # -- Set up recorder ----------------------------------------------------
    from keysay.audio.recorder import Recorder, MicrophoneNotFoundError

    recorder = Recorder()

    # -- Transcription lock (prevent overlapping transcriptions) ------------
    transcribing_lock = threading.Lock()

    # -- Hotkey callbacks ---------------------------------------------------
    def on_press():
        if not transcribing_lock.acquire(blocking=False):
            return  # Already transcribing, ignore this press.
        try:
            print("Recording...")
            recorder.start()
        except MicrophoneNotFoundError as exc:
            logger.error("Microphone error: %s", exc)
            transcribing_lock.release()
        except Exception as exc:
            logger.error("Failed to start recording: %s", exc)
            transcribing_lock.release()

    def on_release():
        # Run transcription in a separate thread to avoid blocking the
        # hotkey listener's CFRunLoop thread.
        def _do_transcribe():
            try:
                audio = recorder.stop()
                if audio.size == 0:
                    print("No audio captured.")
                    return

                duration = audio.size / 16_000
                print(f"Transcribing {duration:.1f}s of audio...")

                text = engine.transcribe(
                    audio,
                    language=cfg.language_for_asr,
                    context=cfg.context_for_asr,
                )

                if text:
                    print(f">>> {text}")
                    from keysay.paste.paster import paste_text
                    if paste_text(text) == "no_permission":
                        # macOS drops the paste keystroke without an error when
                        # the process is not Accessibility-trusted, so this is
                        # the only place the user can learn it happened.
                        print("(!) Not trusted for Accessibility - nothing was "
                              "pasted. The text is on the clipboard: press "
                              "Cmd+V.")
                        print("    System Settings > Privacy & Security > "
                              "Accessibility: remove this entry with the minus "
                              "button and add it again with plus, then "
                              "restart. A grant is tied to the code signature "
                              "it was added with, so an entry that is already "
                              "switched on can still be dead.")
                else:
                    print("(no speech detected)")
            except Exception as exc:
                logger.error("Transcription failed: %s", exc)
            finally:
                transcribing_lock.release()

        threading.Thread(target=_do_transcribe, name="keysay-transcribe", daemon=True).start()

    # -- Start hotkey listener ----------------------------------------------
    from keysay.hotkey.cgevent_listener import HotkeyListener

    listener = HotkeyListener(
        keycode=cfg.hotkey_keycode,
        is_modifier=cfg.hotkey_is_modifier,
        on_press=on_press,
        on_release=on_release,
    )
    listener.start()

    hotkey_name = cfg.hotkey_name or f"keycode {cfg.hotkey_keycode}"
    print(f"\nkeysay ready. Press [{hotkey_name}] to record. Ctrl+C to quit.\n")

    # -- Block until Ctrl+C -------------------------------------------------
    try:
        threading.Event().wait()  # Block forever (interruptible by Ctrl+C).
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        listener.stop()
        engine.unload_model()
        print("Goodbye.")


if __name__ == "__main__":
    main()
