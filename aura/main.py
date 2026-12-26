"""CLI entry point for the Aura (Skydive clone) MVP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aura.agent import AuraAgent
from aura.audio import load_audio_file, record_audio
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import GeminiClient, MockGeminiClient
from aura.screen import capture_screenshot, make_placeholder_screenshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aura",
        description="Aura MVP — single-screen voice-to-desktop action loop powered by Google AI Studio.",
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
        help="Record a voice command from the microphone (default when neither --audio nor --text is set).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Record microphone audio for a fixed number of seconds instead of Enter-to-stop.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Maximum plan/execute/validate attempts before stopping (default from MAX_RETRIES or 3).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and validate actions and write JSON files without moving the mouse or pressing keys.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run the full loop offline using mock Gemini responses and synthetic screenshots.",
    )
    parser.add_argument(
        "--mock-retry",
        action="store_true",
        help="With --mock, simulate a failed validation on attempt 1 so you can see the retry loop.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory where screenshots and action/validation JSON artifacts are saved.",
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

    if use_mock:
        brain = MockGeminiClient(fail_first_validation=args.mock_retry)
        screenshot_fn = lambda: make_placeholder_screenshot(label="MOCK")  # noqa: E731
    else:
        brain = GeminiClient(config)
        screenshot_fn = capture_screenshot

    executor = ActionExecutor(dry_run=config.dry_run, move_duration=config.mouse_move_duration)
    agent = AuraAgent(config=config, brain=brain, executor=executor, screenshot_fn=screenshot_fn)

    try:
        if args.text is not None:
            summary = agent.run(args.text)
        elif args.audio is not None:
            audio_bytes, mime_type = load_audio_file(args.audio)
            summary = agent.run_from_audio(audio_bytes, mime_type=mime_type)
        elif use_mock:
            summary = agent.run_from_audio(b"mock-wav-bytes", mime_type="audio/wav")
        else:
            audio_bytes, mime_type = record_audio(
                sample_rate=config.sample_rate,
                duration_seconds=args.seconds,
            )
            summary = agent.run_from_audio(audio_bytes, mime_type=mime_type)
    except KeyboardInterrupt:
        print("\nAborted by user.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\n=== Result ===")
    print(f"Command         : {summary.transcript}")
    print(f"Success         : {summary.success}")
    print(f"Completed steps : {len(summary.completed_steps)}")
    print(f"Total executions: {len(summary.attempts)}")
    print(f"Message         : {summary.final_message}")
    if summary.run_dir:
        print(f"Artifacts saved to: {summary.run_dir}")

    return 0 if summary.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
