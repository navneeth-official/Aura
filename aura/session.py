"""Persistent voice session loop with 'Hey Aura' wake word and 'Quit Aura' shutdown."""

from __future__ import annotations

import queue
import re
import threading
import time
from typing import TYPE_CHECKING, Callable

from aura.audio import record_audio, record_chunk, record_until_silence
from aura.config import AuraConfig
from aura.events import AuraUIEvent, EventCallback
from aura.gemini_client import AuraBrain
from aura.parallel_executor import ParallelExecutor
from aura.schemas import RunSummary

if TYPE_CHECKING:
    from aura.subtitle import SubtitleOverlay
    from aura.voice_io import AlwaysOnVoiceListener, SpeechOutput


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


def _build_wake_pattern(norm_wake: str) -> re.Pattern[str]:
    """Build a flexible regex matching the configured wake phrase (including 'Hey Aura' STT quirks)."""
    if norm_wake == "hey aura":
        # Tolerate common Gemini STT spellings like "Hey, Aura!" / "Hey Ahora" / "Hey Ora"
        return re.compile(r"\bhey[\s,.:;!?-]+(?:aura|ahora|ora)\b[\s,.:;!?-]*", flags=re.IGNORECASE)
    tokens = [re.escape(tok) for tok in norm_wake.split()]
    body = r"[\s,.:;!?-]+".join(tokens)
    return re.compile(rf"\b{body}\b[\s,.:;!?-]*", flags=re.IGNORECASE)


def parse_wake_utterance(
    text: str,
    *,
    wake_word: str = "hey aura",
    quit_phrase: str = "quit aura",
) -> tuple[str, str | None]:
    """Classify a transcribed wake-listener utterance.

    Returns:
        ("quit", None)          -> user explicitly said "Quit Aura"
        ("wake", "<command>")   -> user said "Hey Aura <command>" in one utterance
        ("wake", None)          -> user said only "Hey Aura" (prompt for command next)
        ("ignore", None)        -> no wake/quit phrase detected
    """
    if is_quit_command(text, quit_phrase=quit_phrase):
        return ("quit", None)

    norm_wake = normalize_speech(wake_word)
    if not norm_wake:
        return ("ignore", None)

    pattern = _build_wake_pattern(norm_wake)
    match = pattern.search(text)
    if not match:
        return ("ignore", None)

    trailing = text[match.end() :].strip()
    if is_quit_command(trailing, quit_phrase=quit_phrase):
        return ("quit", None)
    return ("wake", trailing if trailing else None)


def _format_wake_label(wake_word: str) -> str:
    return " ".join(part.capitalize() for part in wake_word.split()) or "Hey Aura"


def _emit(on_event: EventCallback | None, event: AuraUIEvent) -> None:
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        pass


def _pop_typed(text_command_queue: queue.Queue[str] | None) -> str | None:
    if text_command_queue is None:
        return None
    try:
        cmd = text_command_queue.get_nowait().strip()
        return cmd or None
    except queue.Empty:
        return None


def _print_summary(summary: RunSummary) -> None:
    print("\n=== Result ===")
    print(f"Command         : {summary.transcript}")
    print(f"Success         : {summary.success}")
    print(f"Tracks          : {len(summary.tracks) or 1}")
    print(f"Completed steps : {len(summary.completed_steps)}")
    print(f"Total executions: {len(summary.attempts)}")
    print(f"Message         : {summary.final_message}")
    if summary.run_dir:
        print(f"Artifacts saved to: {summary.run_dir}")


def run_voice_session(
    config: AuraConfig,
    brain: AuraBrain,
    runner: ParallelExecutor,
    *,
    initial_command: str | None = None,
    record_initial_fn: Callable[[], tuple[bytes, str]] | None = None,
    record_chunk_fn: Callable[[], tuple[bytes, str, float]] | None = None,
    record_command_fn: Callable[[], tuple[bytes, str] | None] | None = None,
    on_event: EventCallback | None = None,
    cancel_event: threading.Event | None = None,
    manual_wake_event: threading.Event | None = None,
    exit_event: threading.Event | None = None,
    text_command_queue: queue.Queue[str] | None = None,
) -> int:
    """Keep Aura running across queries, waking on launch and on 'Hey Aura', exiting on 'Quit Aura'."""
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

    wake_label = _format_wake_label(config.wake_word)
    quit_label = _format_wake_label(config.quit_phrase)
    pending_command: str | None = initial_command

    # Wake immediately on launch and capture the first instruction
    if pending_command is None and not (exit_event and exit_event.is_set()):
        print(f"[Aura] Ready. Speak your first command (say '{quit_label}' anytime to exit).")
        _emit(
            on_event,
            AuraUIEvent(
                status="listening",
                headline="Listening...",
                detail=f"Speak your command or type below (say '{quit_label}' to exit)",
                log_line="Aura woke up and is listening for your first command.",
            ),
        )
        audio_bytes, mime_type = record_initial_fn()
        typed_during_init = _pop_typed(text_command_queue)
        if exit_event and exit_event.is_set():
            return 0
        if typed_during_init:
            pending_command = typed_during_init
        elif audio_bytes:
            print("[i] Transcribing voice command...")
            _emit(
                on_event,
                AuraUIEvent(status="thinking", headline="Transcribing...", detail="Converting speech to text"),
            )
            transcript = brain.transcribe_audio(audio_bytes, mime_type=mime_type).strip()
            if not transcript:
                print("[Aura] Didn't catch any speech. Going to sleep...")
            elif is_quit_command(transcript, quit_phrase=config.quit_phrase):
                print("[Aura] Quit command received. Shutting down.")
                return 0
            else:
                # Allow optional leading wake phrase on the very first command too
                action, extracted = parse_wake_utterance(
                    transcript,
                    wake_word=config.wake_word,
                    quit_phrase=config.quit_phrase,
                )
                pending_command = extracted if action == "wake" and extracted else transcript

    while not (exit_event and exit_event.is_set()):
        if pending_command is None:
            typed_cmd = _pop_typed(text_command_queue)
            if typed_cmd:
                if is_quit_command(typed_cmd, quit_phrase=config.quit_phrase):
                    print("[Aura] Quit command received. Shutting down.")
                    return 0
                pending_command = typed_cmd

        if pending_command:
            if is_quit_command(pending_command, quit_phrase=config.quit_phrase):
                print("[Aura] Quit command received. Shutting down.")
                return 0
            if cancel_event is not None:
                cancel_event.clear()
            print(f"\n[i] Executing command: {pending_command}")
            _emit(
                on_event,
                AuraUIEvent(
                    status="thinking",
                    headline="Planning...",
                    detail="Breaking your request into ordered tasks",
                    transcript=pending_command,
                    tracks=[],
                    log_line=f"Command: {pending_command}",
                ),
            )
            try:
                summary = runner.run(pending_command)
                _print_summary(summary)
                if cancel_event is not None and cancel_event.is_set():
                    _emit(
                        on_event,
                        AuraUIEvent(
                            status="stopped",
                            headline="Stopped",
                            detail="Cancelled by user",
                            transcript=pending_command,
                            log_line="Execution stopped by user.",
                        ),
                    )
                elif summary.success:
                    _emit(
                        on_event,
                        AuraUIEvent(
                            status="done",
                            headline="Done",
                            detail=summary.final_message,
                            transcript=pending_command,
                            log_line=summary.final_message,
                        ),
                    )
                else:
                    _emit(
                        on_event,
                        AuraUIEvent(
                            status="error",
                            headline="Needs attention",
                            detail=summary.final_message,
                            transcript=pending_command,
                            log_line=summary.final_message,
                        ),
                    )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                # Never crash the persistent Aura server on an unexpected runtime error
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"\n[Aura] Error while executing command (staying alive): {err_msg}")
                _emit(
                    on_event,
                    AuraUIEvent(
                        status="error",
                        headline="Error",
                        detail=err_msg[:180],
                        log_line=f"Error: {err_msg}",
                    ),
                )
            pending_command = None
            if cancel_event is not None:
                cancel_event.clear()
            if on_event is not None and not (exit_event and exit_event.is_set()):
                time.sleep(0.8)

        if exit_event and exit_event.is_set():
            break

        print(
            f"\n[Aura] Sleeping — say '{wake_label}' to wake me up for the next command, "
            f"or '{quit_label}' to exit."
        )
        _emit(
            on_event,
            AuraUIEvent(
                status="sleeping",
                headline=f"Say '{wake_label}'",
                detail="Sleeping · click orb or press Cmd+D to type",
                log_line=f"Sleeping. Say '{wake_label}' to wake.",
            ),
        )

        # Wake-word listener loop
        while pending_command is None and not (exit_event and exit_event.is_set()):
            typed_cmd = _pop_typed(text_command_queue)
            if typed_cmd:
                pending_command = typed_cmd
                break

            if manual_wake_event is not None and manual_wake_event.is_set():
                manual_wake_event.clear()
                print("[Aura] Woken manually! Listening for your command...")
                _emit(
                    on_event,
                    AuraUIEvent(
                        status="listening",
                        headline="Listening...",
                        detail="Speak your command now",
                        log_line="Woken manually.",
                    ),
                )
                captured = record_command_fn()
                if captured is None:
                    typed_after = _pop_typed(text_command_queue)
                    if typed_after:
                        pending_command = typed_after
                        break
                    print("[Aura] No command heard. Going back to sleep.")
                    break
                cmd_bytes, cmd_mime = captured
                _emit(on_event, AuraUIEvent(status="thinking", headline="Transcribing...", detail="Converting speech"))
                cmd_text = brain.transcribe_audio(cmd_bytes, mime_type=cmd_mime).strip()
                if not cmd_text:
                    print("[Aura] Empty transcript. Going back to sleep.")
                    break
                if is_quit_command(cmd_text, quit_phrase=config.quit_phrase):
                    print("[Aura] Quit command received. Shutting down.")
                    return 0
                pending_command = cmd_text
                break

            wav_bytes, mime_type, rms = record_chunk_fn()
            if exit_event and exit_event.is_set():
                break
            typed_after_chunk = _pop_typed(text_command_queue)
            if typed_after_chunk:
                pending_command = typed_after_chunk
                break
            if manual_wake_event is not None and manual_wake_event.is_set():
                continue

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
                _emit(
                    on_event,
                    AuraUIEvent(
                        status="listening",
                        headline="Listening...",
                        detail="Heard wake phrase — speak your command",
                        log_line=f"Heard '{wake_label}'. Listening...",
                    ),
                )
                captured = record_command_fn()
                if captured is None:
                    print("[Aura] No command heard. Going back to sleep.")
                    break
                cmd_bytes, cmd_mime = captured
                print("[i] Transcribing voice command...")
                _emit(on_event, AuraUIEvent(status="thinking", headline="Transcribing...", detail="Converting speech"))
                cmd_text = brain.transcribe_audio(cmd_bytes, mime_type=cmd_mime).strip()
                if not cmd_text:
                    print("[Aura] Empty transcript. Going back to sleep.")
                    break
                if is_quit_command(cmd_text, quit_phrase=config.quit_phrase):
                    print("[Aura] Quit command received. Shutting down.")
                    return 0
                pending_command = cmd_text
                break

    return 0


def _join_names(names: list[str]) -> str:
    cleaned = [n.strip() for n in names if n.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    if len(cleaned) <= 4:
        return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"
    return f"{', '.join(cleaned[:3])}, and {len(cleaned) - 3} more"


def build_spoken_summary(summary: RunSummary, *, cancelled: bool = False) -> str:
    """Build a natural, concise TTS summary of executed tasks, optional future tip, and follow-up question."""
    tip = f" Tip for next time: {summary.reflection.strip()}" if getattr(summary, "reflection", None) else ""
    if cancelled:
        msg = summary.final_message.strip() if summary.final_message else "I stopped the current tasks."
        return f"{msg}{tip} Is there anything else you'd like me to do?"

    tracks = summary.tracks or []
    succeeded = [t for t in tracks if t.success]
    failed = [t for t in tracks if not t.success]

    if summary.success:
        if succeeded:
            names = _join_names([t.name for t in succeeded])
            return f"Done! I completed {names}.{tip} Is there anything else you'd like me to do?"
        return f"Done! I completed your request.{tip} Is there anything else you'd like me to do?"

    if succeeded and failed:
        fail_name = failed[0].name
        return (
            f"I completed {len(succeeded)} out of {len(tracks)} tasks, "
            f"but couldn't finish {fail_name}.{tip} Would you like me to try again or do something else?"
        )
    if failed:
        return (
            f"I couldn't complete {failed[0].name}.{tip} "
            "Would you like me to try again or do something else?"
        )
    if summary.final_message:
        return f"{summary.final_message.strip()}{tip} Would you like me to try something else?"
    return f"I couldn't finish that task.{tip} Would you like me to try something else?"


def run_continuous_session(
    config: AuraConfig,
    brain: AuraBrain,
    runner: ParallelExecutor,
    *,
    listener: AlwaysOnVoiceListener,
    speaker: SpeechOutput | None = None,
    subtitles: SubtitleOverlay | None = None,
    initial_command: str | None = None,
    on_event: EventCallback | None = None,
    cancel_event: threading.Event | None = None,
    exit_event: threading.Event | None = None,
    text_command_queue: queue.Queue[str] | None = None,
) -> int:
    """Hands-free always-on voice session with mid-task recursive interrupts, TTS replies, and desktop subtitles."""
    wake_label = _format_wake_label(config.wake_word)
    quit_label = _format_wake_label(config.quit_phrase)
    pending_command: str | None = initial_command

    def _sub(badge: str, text: str) -> None:
        if subtitles is not None:
            try:
                subtitles.show(badge, text)
            except Exception:
                pass

    def _say(text: str) -> None:
        if speaker is not None:
            speaker.speak(text, blocking=True)
        else:
            _sub("AURA", text)

    def _should_exit() -> bool:
        return bool(
            (exit_event is not None and exit_event.is_set())
            or listener.quit_event.is_set()
        )

    # Greet user aloud, then start the single-owner background mic listener
    if pending_command is None and not _should_exit():
        print(f"[Aura] Always-on voice ready. Speak your first command (say '{wake_label}' anytime, or '{quit_label}' to exit).")
        _emit(
            on_event,
            AuraUIEvent(
                status="listening",
                headline="Listening...",
                detail=f"Always-on mic active · say '{quit_label}' to exit",
                log_line="Aura woke up with always-on voice listening.",
            ),
        )
        _sub("LISTENING", f"Aura is ready — speak your command (or say '{quit_label}' to exit)")
        _say("Aura is ready. What would you like me to do?")
        listener.direct_listen_event.set()
    listener.start()

    try:
        while not _should_exit():
            if pending_command is None:
                typed_cmd = _pop_typed(text_command_queue)
                if typed_cmd:
                    pending_command = typed_cmd
                else:
                    try:
                        pending_command = listener.command_queue.get(timeout=0.25)
                    except queue.Empty:
                        continue

            if not pending_command:
                pending_command = None
                continue

            if is_quit_command(pending_command, quit_phrase=config.quit_phrase):
                print("[Aura] Quit command received. Shutting down.")
                _say("Goodbye! Shutting down Aura.")
                return 0

            cmd = pending_command
            pending_command = None

            if cancel_event is not None:
                cancel_event.clear()
            if listener.interrupt_queue.empty():
                listener.interrupt_event.clear()

            print(f"\n[i] Executing command: {cmd}")
            _sub("YOU", cmd)
            _emit(
                on_event,
                AuraUIEvent(
                    status="thinking",
                    headline="Planning...",
                    detail="Breaking your request into ordered tasks",
                    transcript=cmd,
                    tracks=[],
                    log_line=f"Command: {cmd}",
                ),
            )

            listener.executing_event.set()
            summary: RunSummary | None = None
            errored: str | None = None
            was_cancelled = False
            try:
                summary = runner.run(cmd)
                _print_summary(summary)
                was_cancelled = bool(cancel_event is not None and cancel_event.is_set())
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                errored = f"{type(exc).__name__}: {exc}"
                print(f"\n[Aura] Error while executing command (staying alive): {errored}")
                _emit(
                    on_event,
                    AuraUIEvent(
                        status="error",
                        headline="Error",
                        detail=errored[:180],
                        log_line=f"Error: {errored}",
                    ),
                )
            finally:
                listener.executing_event.clear()
                if cancel_event is not None:
                    cancel_event.clear()

            if _should_exit():
                _say("Goodbye! Shutting down Aura.")
                return 0

            if errored is not None:
                _say("I hit an error while running that task. Is there anything else you'd like me to try?")
            elif summary is not None:
                was_stopped = was_cancelled or summary.interrupted
                spoken = build_spoken_summary(summary, cancelled=was_stopped)
                _emit(
                    on_event,
                    AuraUIEvent(
                        status="stopped" if was_stopped else ("done" if summary.success else "error"),
                        headline="Stopped" if was_stopped else ("Done" if summary.success else "Needs attention"),
                        detail=summary.final_message,
                        transcript=cmd,
                        log_line=summary.final_message,
                    ),
                )
                _say(spoken)

            if _should_exit():
                _say("Goodbye! Shutting down Aura.")
                return 0

            # Briefly allow a direct spoken answer to "Is there anything else...?" without repeating "Hey Aura"
            listener.direct_listen_event.set()
            print(
                f"\n[Aura] Listening — answer directly or say '{wake_label}' anytime, "
                f"or '{quit_label}' to exit."
            )
            _emit(
                on_event,
                AuraUIEvent(
                    status="sleeping",
                    headline=f"Say '{wake_label}'",
                    detail="Always-on mic ready for your next command",
                    log_line=f"Ready. Say '{wake_label}' for your next command.",
                ),
            )
            _sub("SLEEPING", f"Say '{wake_label}' for your next command (or '{quit_label}' to exit)")
    finally:
        listener.executing_event.clear()
        listener.stop()

    return 0


