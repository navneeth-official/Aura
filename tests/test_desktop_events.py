from __future__ import annotations

import queue
import threading
from pathlib import Path

from aura.config import AuraConfig
from aura.desktop import _update_env_file, render_orb_frame
from aura.events import (
    DoubleEscapeDetector,
    duration_for_mouse_speed,
    speed_label_for_duration,
)
from aura.schemas import RunSummary
from aura.session import run_voice_session


def test_double_escape_detector():
    det = DoubleEscapeDetector(window_seconds=1.0)
    assert det.register_press(now=10.0) is False
    # Too slow -> resets timer
    assert det.register_press(now=11.5) is False
    # Fast second press within 1.0s -> triggers stop
    assert det.register_press(now=12.1) is True
    # Must require another double press after firing
    assert det.register_press(now=12.2) is False


def test_mouse_speed_presets():
    assert duration_for_mouse_speed("deliberate") == 0.55
    assert duration_for_mouse_speed("balanced") == 0.25
    assert duration_for_mouse_speed("fast") == 0.10
    assert speed_label_for_duration(0.55) == "deliberate"
    assert speed_label_for_duration(0.25) == "balanced"
    assert speed_label_for_duration(0.10) == "fast"


def test_render_orb_frame_all_states():
    for status in ("sleeping", "listening", "thinking", "working", "done", "stopped", "error"):
        img = render_orb_frame(44, status, 0.7)
        assert img.size == (44, 44)


def test_update_env_file_preserves_api_key_and_comments(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# User config\n"
        "GEMINI_API_KEY=keep_me_secret\n"
        "WAKE_WORD=aura\n"
        "MAX_RETRIES=3\n",
        encoding="utf-8",
    )
    _update_env_file(
        env_file,
        {
            "WAKE_WORD": "hey aura",
            "MAX_RETRIES": "0",
            "HIDE_HUD_DURING_CAPTURE": "true",
        },
    )
    text = env_file.read_text(encoding="utf-8")
    assert "# User config" in text
    assert "GEMINI_API_KEY=keep_me_secret" in text
    assert "WAKE_WORD=hey aura" in text
    assert "MAX_RETRIES=0" in text
    assert "HIDE_HUD_DURING_CAPTURE=true" in text


def test_voice_session_accepts_typed_commands_and_exit_event(tmp_path: Path):
    cfg = AuraConfig(
        gemini_api_key="test",
        transcribe_api_key="test",
        vision_api_key="test",
        runs_dir=tmp_path / "runs",
        save_artifacts=False,
    )
    typed_q: queue.Queue[str] = queue.Queue()
    typed_q.put("Open Notes and write hello")
    exit_ev = threading.Event()
    executed: list[str] = []

    class DummyBrain:
        def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
            return ""

    class DummyRunner:
        def run(self, command: str) -> RunSummary:
            executed.append(command)
            exit_ev.set()
            return RunSummary(transcript=command, success=True, final_message="done")

    code = run_voice_session(
        cfg,
        DummyBrain(),
        DummyRunner(),
        record_initial_fn=lambda: (b"", "audio/wav"),
        record_chunk_fn=lambda: (b"", "audio/wav", 0.0),
        text_command_queue=typed_q,
        exit_event=exit_ev,
    )
    assert code == 0
    assert executed == ["Open Notes and write hello"]
