"""Persistent voice session loop with 'Aura' wake word and 'Quit Aura' shutdown."""

from __future__ import annotations

import re
from typing import Callable

from aura.audio import record_audio, record_chunk, record_until_silence
from aura.config import AuraConfig
from aura.gemini_client import AuraBrain
from aura.parallel_executor import ParallelExecutor
from aura.schemas import RunSummary


def normalize_speech(text: str) -> str:
    """Lowercase text and strip punctuation for robust wake/quit phrase matching."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_quit_command(text: str, quit_phrase: str = "quit aura") -> bool:
    """Return True if the user explicitly asked to stop Aura."""
    norm_text = normalize_speech(text)
    norm_quit = normalize_speech(quit_phrase)
    if not norm_text or not norm_quit:
        return False
    return bool(re.search(rf"\b{re.escape(norm_quit)}\b", norm_text))


def parse_wake_utterance(
    text: str,
    *,
    wake_word: str = "aura",
    quit_phrase: str = "quit aura",
) -> tuple[str, str | None]:
    """Classify a transcribed wake-listener utterance.

    Returns:
        ("quit", None)          -> user explicitly said "Quit Aura"
        ("wake", "<command>")   -> user said "Aura <command>" in one utterance
        ("wake", None)          -> user said only "Aura" (prompt for command next)
        ("ignore", None)        -> no wake/quit phrase detected
    """
    if is_quit_command(text, quit_phrase=quit_phrase):
        return ("quit", None)

    norm_wake = normalize_speech(wake_word)
    if not norm_wake:
        return ("ignore", None)

    # Search for wake word on the original text so extracted command keeps casing/punctuation
    match = re.search(rf"\b{re.escape(norm_wake)}\b[\s,.:;!?-]*", text, flags=re.IGNORECASE)
    if not match:
        return ("ignore", None)

    trailing = text[match.end() :].strip()
    if is_quit_command(trailing, quit_phrase=quit_phrase):
        return ("quit", None)
    return ("wake", trailing if trailing else None)


def _print_summary(summary: RunSummary) -> None:
    print("\n=== Result ===")
    print(f"Command         : {summary.transcript}")
    print(f"Success         : {summary.success}")
    print(f"Tracks          : {len(summary.tracks) or 1}")
    print(f"Completed steps : {len(summary.completed_steps)}")
    print(f"Total executions: {len(summary.attempts)}")
    if summary.timing:
        t = summary.timing
        mode = t.get("mode", "unknown")
        model = t.get("model", "")
        total_s = t.get("total_elapsed_seconds")
        print(f"Mode / Model    : {mode} ({model})")
        if total_s is not None:
            print(f"Total elapsed   : {total_s:.2f}s")
        if "avg_model_latency_seconds" in t and t.get("actions_executed", 0) > 0:
            print(
                f"Model latency   : avg={t['avg_model_latency_seconds']:.2f}s "
                f"(min={t.get('min_model_latency_seconds', 0.0):.2f}s, "
                f"max={t.get('max_model_latency_seconds', 0.0):.2f}s)"
            )
        if t.get("connect_seconds"):
            print(f"Connect time    : {t['connect_seconds']:.2f}s")
        per_task = t.get("per_task") or []
        if per_task:
            print("Per-task times  :")
            for item in per_task:
                el = item.get("elapsed_s")
                el_str = f"{el:.2f}s" if el is not None else "n/a"
                print(
                    f"  - {item.get('task')}: {item.get('name')} -> {el_str} "
                    f"({item.get('steps', 0)} step(s))"
                )
    print(f"Message         : {summary.final_message}")
    if summary.run_dir:
        print(f"Artifacts saved to: {summary.run_dir}")


def run_voice_session(
    config: AuraConfig,
    brain: AuraBrain,
    runner: object,
    *,
    initial_command: str | None = None,
    record_initial_fn: Callable[[], tuple[bytes, str]] | None = None,
    record_chunk_fn: Callable[[], tuple[bytes, str, float]] | None = None,
    record_command_fn: Callable[[], tuple[bytes, str] | None] | None = None,
) -> int:
    """Keep Aura running across queries, waking on 'Aura' and exiting only on 'Quit Aura'."""
    if record_initial_fn is None:
        record_initial_fn = lambda: record_audio(sample_rate=config.sample_rate)  # noqa: E731
    if record_chunk_fn is None:
        record_chunk_fn = lambda: record_chunk(  # noqa: E731
            config.wake_chunk_seconds,
            sample_rate=config.sample_rate,
        )
    if record_command_fn is None:
        record_command_fn = lambda: record_until_silence(  # noqa: E731
            sample_rate=config.sample_rate,
            silence_rms_threshold=config.silence_rms_threshold,
            silence_duration=config.command_silence_seconds,
            max_duration=config.command_max_seconds,
        )

    pending_command: str | None = initial_command

    # Run the first voice query immediately if none was passed
    if pending_command is None:
        print(
            f"[Aura] Ready. Speak your first command (say '{config.quit_phrase.title()}' anytime to exit)."
        )
        audio_bytes, mime_type = record_initial_fn()
        print("[i] Transcribing voice command...")
        transcript = brain.transcribe_audio(audio_bytes, mime_type=mime_type).strip()
        if not transcript:
            print("[Aura] Didn't catch any speech. Entering wake-word standby...")
        elif is_quit_command(transcript, quit_phrase=config.quit_phrase):
            print("[Aura] Quit command received. Shutting down.")
            return 0
        else:
            # Allow optional leading wake word on the very first command too
            action, extracted = parse_wake_utterance(
                transcript,
                wake_word=config.wake_word,
                quit_phrase=config.quit_phrase,
            )
            pending_command = extracted if action == "wake" and extracted else transcript

    while True:
        if pending_command:
            print(f"\n[i] Executing command: {pending_command}")
            try:
                summary = runner.run(pending_command)
                _print_summary(summary)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                # Never crash the persistent Aura server on an unexpected runtime error
                print(f"\n[Aura] Error while executing command (staying alive): {type(exc).__name__}: {exc}")
            pending_command = None

        print(
            f"\n[Aura] Standby — say '{config.wake_word.title()}' to wake me up for the next command, "
            f"or '{config.quit_phrase.title()}' to exit."
        )

        # Wake-word listener loop
        while pending_command is None:
            wav_bytes, mime_type, rms = record_chunk_fn()
            if rms < config.silence_rms_threshold:
                continue

            try:
                heard = brain.transcribe_audio(wav_bytes, mime_type=mime_type).strip()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"[Aura] Wake transcription error (continuing to listen): {exc}")
                continue

            if not heard:
                continue
            print(f"[wake] Heard: {heard}")

            kind, inline_cmd = parse_wake_utterance(
                heard,
                wake_word=config.wake_word,
                quit_phrase=config.quit_phrase,
            )
            if kind == "quit":
                print("[Aura] Quit command received. Shutting down.")
                return 0
            if kind == "wake":
                if inline_cmd:
                    print(f"[Aura] Awake! Got command: {inline_cmd}")
                    pending_command = inline_cmd
                    break
                print("[Aura] Awake! Listening for your command...")
                captured = record_command_fn()
                if captured is None:
                    print("[Aura] No command heard. Returning to wake-word standby.")
                    continue
                cmd_bytes, cmd_mime = captured
                print("[i] Transcribing voice command...")
                cmd_text = brain.transcribe_audio(cmd_bytes, mime_type=cmd_mime).strip()
                if not cmd_text:
                    print("[Aura] Empty transcript. Returning to wake-word standby.")
                    continue
                if is_quit_command(cmd_text, quit_phrase=config.quit_phrase):
                    print("[Aura] Quit command received. Shutting down.")
                    return 0
                pending_command = cmd_text
                break
