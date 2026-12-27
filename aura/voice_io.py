"""Always-on hands-free voice listener (wake + mid-task interrupts) and native TTS voice output."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

from aura.audio import record_until_silence
from aura.config import AuraConfig
from aura.gemini_client import AuraBrain


def _normalize_speech(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_quit_phrase(text: str, quit_phrase: str = "quit aura") -> bool:
    norm_text = _normalize_speech(text)
    norm_quit = _normalize_speech(quit_phrase)
    if not norm_text or not norm_quit:
        return False
    return bool(re.search(rf"\b{re.escape(norm_quit)}\b", norm_text))


def _match_wake(text: str, wake_word: str = "hey aura", quit_phrase: str = "quit aura") -> tuple[str, str | None]:
    if _is_quit_phrase(text, quit_phrase=quit_phrase):
        return ("quit", None)
    norm_wake = _normalize_speech(wake_word)
    if not norm_wake:
        return ("ignore", None)
    if norm_wake == "hey aura":
        pattern = re.compile(r"\bhey[\s,.:;!?-]+(?:aura|ahora|ora)\b[\s,.:;!?-]*", flags=re.IGNORECASE)
    else:
        tokens = [re.escape(tok) for tok in norm_wake.split()]
        pattern = re.compile(rf"\b{r'[\s,.:;!?-]+'.join(tokens)}\b[\s,.:;!?-]*", flags=re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return ("ignore", None)
    trailing = text[match.end() :].strip()
    if _is_quit_phrase(trailing, quit_phrase=quit_phrase):
        return ("quit", None)
    return ("wake", trailing if trailing else None)


_MID_TASK_INTERRUPT_RE = re.compile(
    r"\b("
    r"aura|ahora|ora"
    r"|stop|cancel|abort|halt|pause|freeze|enough"
    r"|never\s+mind|forget\s+it|don'?t\s+scroll|stop\s+scrolling"
    r"|instead|switch\s+to|change\s+(?:it|that|this|the)"
    r"|search\s+in\s+chrome|open\s+chrome|use\s+chrome|try\s+chrome|use\s+(?:a\s+)?filter"
    r"|just\s+(?:give|tell|show|read)\s+me|already\s+(?:seen|found|saw)|what\s+(?:have|did)\s+you\s+(?:see|find)"
    r")\b",
    flags=re.IGNORECASE,
)


def _is_mid_task_interrupt(text: str) -> bool:
    """Return True if an utterance spoken while Aura is executing looks like a stop/redirect/modification."""
    return bool(_MID_TASK_INTERRUPT_RE.search(text or ""))


class SpeechOutput:
    """Zero-dependency TTS speaker (macOS `say`, Linux `spd-say`/`espeak`) with echo-guard flag."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        speaking_event: threading.Event | None = None,
        subtitle_fn: Callable[[str, str], None] | None = None,
        rate_wpm: int = 185,
    ) -> None:
        self.enabled = enabled
        self.speaking_event = speaking_event or threading.Event()
        self.subtitle_fn = subtitle_fn
        self.rate_wpm = rate_wpm
        self._lock = threading.Lock()
        self._backend = self._detect_backend()

    @staticmethod
    def _detect_backend() -> str | None:
        if sys.platform == "darwin" and shutil.which("say"):
            return "say"
        if shutil.which("spd-say"):
            return "spd-say"
        if shutil.which("espeak"):
            return "espeak"
        return None

    def speak(self, text: str, *, blocking: bool = True) -> None:
        """Speak text aloud and mirror it to desktop subtitles while suppressing mic echo."""
        message = (text or "").strip()
        if not message:
            return
        print(f"[Aura voice] {message}")
        if self.subtitle_fn is not None:
            try:
                self.subtitle_fn("AURA", message)
            except Exception:
                pass
        if not self.enabled or self._backend is None:
            return

        def _do_speak() -> None:
            with self._lock:
                self.speaking_event.set()
                try:
                    if self._backend == "say":
                        cmd = ["say", "-r", str(self.rate_wpm), message]
                    elif self._backend == "spd-say":
                        cmd = ["spd-say", "--wait", message]
                    else:
                        cmd = ["espeak", message]
                    subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=30,
                        check=False,
                    )
                except Exception:
                    pass
                finally:
                    # Brief tail delay so room echo decays before mic resumes wake detection
                    time.sleep(0.25)
                    self.speaking_event.clear()

        if blocking:
            _do_speak()
        else:
            threading.Thread(target=_do_speak, daemon=True).start()


class AlwaysOnVoiceListener:
    """Single-owner background microphone listener supporting hands-free wake AND mid-task interrupts.

    - Owns the microphone continuously in one daemon thread (zero portaudio contention).
    - Uses VAD (`record_until_silence`) so full multi-clause voice queries are NEVER cut off
      and NO manual Enter press is required!
    - Skips silent windows with zero Gemini API calls.
    - Suppresses self-echo while `speaking_event` is set.
    - Routes 'Hey Aura' utterances into `command_queue` when idle, or `interrupt_queue` (+ sets
      `interrupt_event`) when `executing_event` is set!
    """

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain,
        *,
        speaker: SpeechOutput | None = None,
        subtitle_fn: Callable[[str, str], None] | None = None,
        executing_event: threading.Event | None = None,
        speaking_event: threading.Event | None = None,
        command_queue: queue.Queue[str] | None = None,
        interrupt_queue: queue.Queue[str] | None = None,
        interrupt_event: threading.Event | None = None,
        quit_event: threading.Event | None = None,
        record_utterance_fn: Callable[[], tuple[bytes, str] | None] | None = None,
        record_followup_fn: Callable[[], tuple[bytes, str] | None] | None = None,
    ) -> None:
        self.config = config
        self.brain = brain
        self.speaker = speaker
        self.subtitle_fn = subtitle_fn
        self.executing_event = executing_event or threading.Event()
        self.speaking_event = speaking_event or threading.Event()
        self.command_queue = command_queue or queue.Queue()
        self.interrupt_queue = interrupt_queue or queue.Queue()
        self.interrupt_event = interrupt_event or threading.Event()
        self.quit_event = quit_event or threading.Event()
        self.waiting_for_answer_event = threading.Event()
        self.answer_queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # When True, the next spoken utterance is treated as a command even without repeating "Hey Aura"
        self.direct_listen_event = threading.Event()

        self._record_utterance_fn = record_utterance_fn or (
            lambda: record_until_silence(
                sample_rate=config.sample_rate,
                silence_rms_threshold=config.silence_rms_threshold,
                silence_duration=config.command_silence_seconds,
                max_duration=max(25.0, config.command_max_seconds),
                start_timeout=2.0,
            )
        )
        self._record_followup_fn = record_followup_fn or (
            lambda: record_until_silence(
                sample_rate=config.sample_rate,
                silence_rms_threshold=config.silence_rms_threshold,
                silence_duration=config.command_silence_seconds,
                max_duration=max(25.0, config.command_max_seconds),
                start_timeout=8.0,
            )
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="aura-voice-listener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def ask_user(self, question: str, *, timeout: float | None = None) -> str | None:
        """Speak a question aloud, show it as a desktop subtitle, and wait hands-free for the user's answer."""
        wait_seconds = timeout if timeout is not None else self.config.ask_user_timeout_seconds
        # Clear any stale answer before speaking the new question
        while not self.answer_queue.empty():
            try:
                self.answer_queue.get_nowait()
            except queue.Empty:
                break

        self._sub("AURA", question)
        self._speak(question)
        self.waiting_for_answer_event.set()
        self._sub("LISTENING", "Waiting for your spoken answer...")
        deadline = time.monotonic() + max(1.0, wait_seconds)
        try:
            while time.monotonic() < deadline and not self._stop_event.is_set() and not self.quit_event.is_set():
                remaining = max(0.1, min(0.25, deadline - time.monotonic()))
                try:
                    ans = self.answer_queue.get(timeout=remaining).strip()
                    if ans:
                        return ans
                except queue.Empty:
                    continue
            return None
        finally:
            self.waiting_for_answer_event.clear()

    def _sub(self, speaker: str, text: str) -> None:
        if self.subtitle_fn is not None:
            try:
                self.subtitle_fn(speaker, text)
            except Exception:
                pass

    def _speak(self, text: str) -> None:
        if self.speaker is not None:
            self.speaker.speak(text, blocking=True)
        else:
            self._sub("AURA", text)

    def _dispatch_utterance(self, command: str) -> None:
        command = command.strip()
        if not command:
            return
        if _is_quit_phrase(command, quit_phrase=self.config.quit_phrase):
            self._sub("YOU", command)
            self.quit_event.set()
            self.interrupt_event.set()
            return
        self._sub("YOU", command)
        if self.waiting_for_answer_event.is_set():
            print(f"\n[voice] Answer: {command}")
            self.answer_queue.put(command)
            return
        if self.executing_event.is_set():
            print(f"\n[interrupt] Heard mid-task modification: {command}")
            self._sub("INTERRUPT", command)
            self.interrupt_queue.put(command)
            self.interrupt_event.set()
        else:
            print(f"\n[voice] Heard command: {command}")
            self.command_queue.put(command)

    def process_once(self) -> bool:
        """Capture and process a single hands-free utterance cycle. Returns True if speech was handled."""
        if self._stop_event.is_set() or self.quit_event.is_set():
            return False
        if self.speaking_event.is_set():
            time.sleep(0.1)
            return False

        answering = self.waiting_for_answer_event.is_set()
        direct = answering or self.direct_listen_event.is_set()
        captured = self._record_followup_fn() if direct else self._record_utterance_fn()
        if captured is None or self._stop_event.is_set() or self.quit_event.is_set():
            if not answering and direct:
                self.direct_listen_event.clear()
            return False
        if self.speaking_event.is_set():
            return False

        audio_bytes, mime_type = captured
        if not audio_bytes:
            return False

        try:
            heard = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type).strip()
        except Exception as exc:
            print(f"[voice] Transcription error (continuing to listen): {exc}")
            return False

        if not heard:
            return False

        print(f"[voice] Heard: {heard}")

        if _is_quit_phrase(heard, quit_phrase=self.config.quit_phrase):
            self._sub("YOU", heard)
            self.quit_event.set()
            self.interrupt_event.set()
            return True

        # Answering a question from Aura's thinking module (highest priority, no wake phrase needed)
        if self.waiting_for_answer_event.is_set():
            self._dispatch_utterance(heard)
            return True

        # Direct listen mode (right after launch or after answering "Hey Aura") accepts any command immediately
        if direct and not self.executing_event.is_set():
            self.direct_listen_event.clear()
            kind, extracted = _match_wake(heard, wake_word=self.config.wake_word, quit_phrase=self.config.quit_phrase)
            cmd = extracted if (kind == "wake" and extracted) else heard
            self._dispatch_utterance(cmd)
            return True

        kind, inline_cmd = _match_wake(heard, wake_word=self.config.wake_word, quit_phrase=self.config.quit_phrase)
        if kind == "quit":
            self._sub("YOU", heard)
            self.quit_event.set()
            self.interrupt_event.set()
            return True

        if kind == "ignore":
            # While executing, accept natural stop / cancel / redirect instructions even without "Hey Aura"!
            if self.executing_event.is_set() and _is_mid_task_interrupt(heard):
                self._dispatch_utterance(heard)
                return True
            if self.executing_event.is_set():
                print(f"[voice] Ignored while executing (say 'Aura' or 'stop' to interrupt): {heard}")
            return False

        if inline_cmd:
            self._dispatch_utterance(inline_cmd)
            return True

        # Standalone "Hey Aura" -> respond aloud + show subtitle, then capture the actual command hands-free!
        self._sub("YOU", heard)
        if self.executing_event.is_set():
            self._speak("Yes, I'm listening. What would you like me to change?")
        else:
            self._speak("Yes, I'm listening!")

        followup = self._record_followup_fn()
        if followup is None or self._stop_event.is_set() or self.quit_event.is_set():
            return True
        f_bytes, f_mime = followup
        if not f_bytes:
            return True
        try:
            cmd_text = self.brain.transcribe_audio(f_bytes, mime_type=f_mime).strip()
        except Exception as exc:
            print(f"[voice] Follow-up transcription error: {exc}")
            return True
        if cmd_text:
            self._dispatch_utterance(cmd_text)
        return True

    def _loop(self) -> None:
        while not self._stop_event.is_set() and not self.quit_event.is_set():
            try:
                self.process_once()
            except Exception as exc:
                print(f"[voice] Listener warning (recovering): {type(exc).__name__}: {exc}")
                time.sleep(0.3)
