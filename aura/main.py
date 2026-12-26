"""CLI entry point for the Aura (Skydive clone) voice desktop agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aura.audio import load_audio_file, record_audio
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import GeminiClient, MockGeminiClient
from aura.live_runner import LiveRunner
from aura.parallel_executor import ParallelExecutor
from aura.screen import capture_screenshot, make_placeholder_screenshot
from aura.session import _print_summary, run_voice_session


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aura",
        description=(
            "Aura — voice-to-desktop agent powered by Google AI Studio. "
            "Defaults to Gemini Live API (gemini-live-1 WebSocket) for low-latency execution; "
            "use --mode sequential (or EXECUTION_MODE=sequential in .env) to revert anytime."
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
        help="Run in continuous microphone session mode (default when neither --audio nor --text is set).",
    )
    parser.add_argument(
        "--mode",
        choices=("live", "sequential", "parallel"),
        default=None,
        help="Execution engine: 'live' (default Gemini Live API), 'sequential' (REST screenshot loop), or 'parallel'.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit after completing a single command instead of staying in wake-word standby.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Record the initial microphone command for a fixed number of seconds instead of Enter-to-stop.",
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
        help="Run the full pipeline offline using mock responses and synthetic screenshots.",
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
            execution_mode=args.mode,
            dry_run=dry_run,
            save_artifacts=not args.no_save,
            runs_dir=args.runs_dir,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if config.execution_mode == "live":
        print(
            f"[config] Mode: live ({config.live_model}, thinking={config.live_thinking_level}; "
            "pass --mode sequential or set EXECUTION_MODE=sequential in .env to revert)."
        )
    elif config.execution_mode == "sequential":
        print(
            "[config] Mode: sequential (REST screenshot loop; one task & full window at a time; "
            "minimizes between tasks; tiles all windows at the end)."
        )
    else:
        print("[config] Mode: parallel (concurrent planning across tracks).")

    if config.max_retries > 0 and config.execution_mode != "live":
        print(
            f"[config] Note: MAX_RETRIES={config.max_retries} (set MAX_RETRIES=0 in .env "
            "to keep retrying until every subtask completes)."
        )

    if use_mock:
        brain = MockGeminiClient(fail_first_validation=args.mock_retry)
        screenshot_fn = lambda: make_placeholder_screenshot(label="MOCK")  # noqa: E731
    else:
        brain = GeminiClient(config)
        screenshot_fn = capture_screenshot

    executor = ActionExecutor(dry_run=config.dry_run, move_duration=config.mouse_move_duration)
    if config.execution_mode == "live" and not use_mock:
        runner: object = LiveRunner(
            config=config,
            brain=brain,
            executor=executor,
            screenshot_fn=screenshot_fn,
        )
    else:
        mock_config = config
        if config.execution_mode == "live" and use_mock:
            from dataclasses import replace

            print("[config] Using offline mock sequential pipeline for --mock.")
            mock_config = replace(config, execution_mode="sequential")
        runner = ParallelExecutor(
            config=mock_config,
            brain=brain,
            executor=executor,
            screenshot_fn=screenshot_fn,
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

        # Default interactive mode: stay alive until user says "Quit Aura", waking on "Aura"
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


if __name__ == "__main__":
    raise SystemExit(main())
