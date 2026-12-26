from __future__ import annotations

from pathlib import Path

from aura.config import AuraConfig
from aura.schemas import RunSummary
from aura.session import is_quit_command, parse_wake_utterance, run_voice_session


def test_is_quit_command():
    assert is_quit_command("Quit Aura")
    assert is_quit_command("please, quit aura!")
    assert is_quit_command("Aura quit aura.")
    assert not is_quit_command("Open Chrome")
    assert not is_quit_command("Aura play music")


def test_parse_wake_utterance():
    assert parse_wake_utterance("Quit Aura") == ("quit", None)
    assert parse_wake_utterance("Aura") == ("wake", None)
    assert parse_wake_utterance("aura.") == ("wake", None)
    assert parse_wake_utterance("Aura, open Chrome and play music") == (
        "wake",
        "open Chrome and play music",
    )
    assert parse_wake_utterance("just background chatter") == ("ignore", None)


class FakeSessionBrain:
    def __init__(self, transcripts: list[str]) -> None:
        self.transcripts = list(transcripts)
        self.calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        self.calls += 1
        return self.transcripts.pop(0)


class FakeRunner:
    def __init__(self, fail_first: bool = False) -> None:
        self.commands: list[str] = []
        self.fail_first = fail_first

    def run(self, command: str) -> RunSummary:
        self.commands.append(command)
        if self.fail_first and len(self.commands) == 1:
            raise RuntimeError("simulated transient crash")
        return RunSummary(
            transcript=command,
            success=True,
            final_message="ok",
        )


def test_voice_session_stays_alive_wakes_on_aura_and_exits_only_on_quit(tmp_path: Path):
    cfg = AuraConfig(
        gemini_api_key="test",
        transcribe_api_key="test",
        vision_api_key="test",
        runs_dir=tmp_path / "runs",
        save_artifacts=False,
        silence_rms_threshold=300.0,
    )
    brain = FakeSessionBrain(
        [
            "Open Finder",                 # initial command
            "random background noise",     # wake chunk without wake word (ignored)
            "Aura",                        # standalone wake word
            "Open Music",                  # follow-up command captured after waking
            "Aura play the first album",   # inline wake + command
            "Quit Aura",                   # explicit exit
        ]
    )
    runner = FakeRunner(fail_first=True)  # verify errors don't kill the session

    chunks = iter(
        [
            (b"quiet", "audio/wav", 50.0),    # skipped due to silence threshold
            (b"noise", "audio/wav", 900.0),
            (b"wake1", "audio/wav", 900.0),
            (b"wake2", "audio/wav", 900.0),
            (b"quit", "audio/wav", 900.0),
        ]
    )

    exit_code = run_voice_session(
        cfg,
        brain,
        runner,
        record_initial_fn=lambda: (b"init", "audio/wav"),
        record_chunk_fn=lambda: next(chunks),
        record_command_fn=lambda: (b"cmd", "audio/wav"),
    )

    assert exit_code == 0
    assert runner.commands == [
        "Open Finder",
        "Open Music",
        "play the first album",
    ]
    # Silent chunk was NOT sent to transcribe_audio
    assert brain.calls == 6
