"""CLI entry point for the Aura (Skydive clone) voice desktop agent."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

from aura.audio import load_audio_file, record_audio
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import GeminiClient, MockGeminiClient
from aura.parallel_executor import ParallelExecutor
from aura.screen import capture_screenshot, make_placeholder_screenshot
from aura.session import _print_summary, run_continuous_session, run_voice_session
from aura.subtitle import SubtitleOverlay
from aura.voice_io import AlwaysOnVoiceListener, SpeechOutput


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aura",
        description=(
            "Aura — sequential voice-to-desktop agent powered by Google AI Studio. "
            "Supports hands-free 'Hey Aura' waking, mid-task recursive modifications, "
            "voice feedback (TTS), and floating desktop subtitles."
        ),
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--audio",
        type=Path,
        help="Path to a pre-recorded voice command audio file (wav, mp3, m4a, etc.).",
    )
    input_group.add_argument(
        "--text",
        type=str,
        help="Skip voice transcription and run with this command text directly.",
    )
    input_group.add_argument(
        "--record",
        action="store_true",
        help="Run in always-on microphone session mode (default when neither --audio nor --text is set).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit after completing a single command instead of staying in wake-word standby.",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Use legacy Enter-to-start/stop recording on the first command instead of hands-free always-on mic.",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable spoken TTS responses from Aura.",
    )
    parser.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Disable the floating desktop subtitle overlay.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Record the initial microphone command for a fixed number of seconds (used with --once or --manual).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Validation-failure replanning limit per track; 0 retries until complete or ambiguous/insufficient info (default from MAX_RETRIES or 0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze, plan, and validate actions and write JSON files without moving the mouse or pressing keys.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run the full pipeline offline using mock Gemini responses and synthetic screenshots.",
    )
    parser.add_argument(
        "--mock-retry",
        action="store_true",
        help="With --mock, simulate a failed validation so you can see replanning from the failed step.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory where screenshots, decomposition, plans, and validation JSON artifacts are saved.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write screenshots or JSON artifacts to disk.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    use_mock = bool(args.mock or args.mock_retry)
    dry_run = bool(args.dry_run or use_mock)

    try:
        config = AuraConfig.from_env(
            require_api_key=not use_mock,
            max_retries=args.max_retries,
            dry_run=dry_run,
            save_artifacts=not args.no_save,
            runs_dir=args.runs_dir,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if config.execution_mode == "sequential":
        print(
            "[config] Mode: sequential (one task & full window at a time; "
            "minimizes between tasks; tiles all windows at the end)."
        )
    else:
        print("[config] Mode: parallel (concurrent planning across tracks).")

    if config.max_retries > 0:
        print(
            f"[config] Note: MAX_RETRIES={config.max_retries} (set MAX_RETRIES=0 in .env "
            "to keep retrying until every subtask completes)."
        )

    is_single_shot = bool(args.text is not None or args.audio is not None or use_mock or args.once)
    use_always_on = bool(config.always_on_voice and not args.manual and not is_single_shot)

    subtitles: SubtitleOverlay | None = None
    listener: AlwaysOnVoiceListener | None = None
    speaker: SpeechOutput | None = None
    interrupt_queue: queue.Queue[str] | None = None
    interrupt_event: threading.Event | None = None

    if use_mock:
        brain = MockGeminiClient(fail_first_validation=args.mock_retry)
        raw_screenshot_fn = lambda: make_placeholder_screenshot(label="MOCK")  # noqa: E731
    else:
        brain = GeminiClient(config)
        raw_screenshot_fn = capture_screenshot

    if use_always_on:
        enable_subs = bool(config.show_subtitles and not args.no_subtitles)
        enable_voice = bool(config.voice_feedback and not args.no_voice)
        subtitles = SubtitleOverlay(enabled=enable_subs)
        subtitles.start()

        speaking_event = threading.Event()
        executing_event = threading.Event()
        interrupt_queue = queue.Queue()
        interrupt_event = threading.Event()
        quit_event = threading.Event()
        command_queue: queue.Queue[str] = queue.Queue()

        speaker = SpeechOutput(
            enabled=enable_voice,
            speaking_event=speaking_event,
            subtitle_fn=subtitles.show,
        )
        listener = AlwaysOnVoiceListener(
            config,
            brain,
            speaker=speaker,
            subtitle_fn=subtitles.show,
            executing_event=executing_event,
            speaking_event=speaking_event,
            command_queue=command_queue,
            interrupt_queue=interrupt_queue,
            interrupt_event=interrupt_event,
            quit_event=quit_event,
        )

        # Hide floating subtitle pill briefly while taking screenshots so Gemini never reads Aura's own text
        def screenshot_fn():  # type: ignore[no-untyped-def]
            if subtitles is not None and enable_subs:
                subtitles.hide_temporarily()
                time.sleep(0.06)
            try:
                return raw_screenshot_fn()
            finally:
                if subtitles is not None and enable_subs:
                    subtitles.restore()
    else:
        screenshot_fn = raw_screenshot_fn

    executor = ActionExecutor(dry_run=config.dry_run, move_duration=config.mouse_move_duration)
    runner = ParallelExecutor(
        config=config,
        brain=brain,
        executor=executor,
        screenshot_fn=screenshot_fn,
        interrupt_queue=interrupt_queue,
        interrupt_event=interrupt_event,
        subtitle_fn=subtitles.show if subtitles is not None else None,
        speak_fn=(lambda msg: speaker.speak(msg, blocking=True)) if speaker is not None else None,
        ask_user_fn=(lambda q: listener.ask_user(q)) if listener is not None else None,
    )

    try:
        # Single-shot modes: --text, --audio, --mock/--mock-retry, or explicit --once
        if args.text is not None:
            summary = runner.run(args.text)
            _print_summary(summary)
            return 0 if summary.success else 1
        if args.audio is not None:
            audio_bytes, mime_type = load_audio_file(args.audio)
            summary = runner.run_from_audio(audio_bytes, mime_type=mime_type)
            _print_summary(summary)
            return 0 if summary.success else 1
        if use_mock:
            summary = runner.run_from_audio(b"mock-wav-bytes", mime_type="audio/wav")
            _print_summary(summary)
            return 0 if summary.success else 1
        if args.once:
            audio_bytes, mime_type = record_audio(
                sample_rate=config.sample_rate,
                duration_seconds=args.seconds,
            )
            summary = runner.run_from_audio(audio_bytes, mime_type=mime_type)
            _print_summary(summary)
            return 0 if summary.success else 1

        # Default interactive mode: always-on hands-free voice + interrupts + TTS + desktop subtitles
        if use_always_on and listener is not None:
            return run_continuous_session(
                config,
                brain,
                runner,
                listener=listener,
                speaker=speaker,
                subtitles=subtitles,
            )

        # Legacy manual Enter-to-start/stop mode (--manual or ALWAYS_ON_VOICE=false)
        return run_voice_session(
            config,
            brain,
            runner,
            record_initial_fn=lambda: record_audio(
                sample_rate=config.sample_rate,
                duration_seconds=args.seconds,
            ),
        )
    except KeyboardInterrupt:
        print("\nAborted by user.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if listener is not None:
            listener.stop()
        if subtitles is not None:
            subtitles.close()


if __name__ == "__main__":
    raise SystemExit(main())
