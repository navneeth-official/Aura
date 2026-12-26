from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.live_runner import LiveRunner, tool_call_to_command
from aura.schemas import ActionCommand, ActionType, ExecutionOutcome
from aura.screen import make_placeholder_screenshot, screenshot_to_jpeg


def _make_config(tmp_path: Path) -> AuraConfig:
    return AuraConfig(
        gemini_api_key="test",
        transcribe_api_key="test",
        vision_api_key="test",
        execution_mode="live",
        action_settle_seconds=0.0,
        runs_dir=tmp_path / "runs",
        dry_run=True,
        save_artifacts=True,
        api_retry_base_seconds=0.01,
        api_retry_max_wait_seconds=0.02,
    )


def _tool_call_msg(call_id: str, name: str, args: dict):
    fc = SimpleNamespace(id=call_id, name=name, args=args)
    return SimpleNamespace(
        go_away=None,
        server_content=SimpleNamespace(output_transcription=None, turn_complete=True),
        tool_call=SimpleNamespace(function_calls=[fc]),
    )


class FakeLiveSession:
    def __init__(self, turns: list[list]):
        self.turns = list(turns)
        self.videos: list[bytes] = []
        self.client_contents: list = []
        self.tool_responses: list = []

    async def send_realtime_input(self, *, video=None, **kwargs):
        if video is not None:
            self.videos.append(video)

    async def send_client_content(self, *, turns=None, turn_complete: bool = True):
        self.client_contents.append(turns)

    async def send_tool_response(self, *, function_responses):
        self.tool_responses.extend(function_responses)

    async def receive(self):
        if not self.turns:
            return
        for msg in self.turns.pop(0):
            yield msg


def test_screenshot_to_jpeg_downscales_retina_image():
    shot = make_placeholder_screenshot(2880, 1800, "RETINA")
    jpeg = screenshot_to_jpeg(shot, max_width=1440, quality=75)
    assert jpeg[:2] == b"\xff\xd8"  # JPEG magic bytes
    assert len(jpeg) < len(shot.png_bytes)


def test_tool_call_to_command_maps_and_clamps_actions():
    click = tool_call_to_command("desktop_click", {"x": 1500, "y": -5, "target": "Dock icon"})
    assert click is not None
    assert click.action == ActionType.CLICK
    assert click.x == 1000 and click.y == 0

    drag = tool_call_to_command(
        "desktop_drag",
        {"x": 100, "y": 100, "end_x": 400, "end_y": 500, "target": "Window titlebar"},
    )
    assert drag is not None and drag.action == ActionType.DRAG
    assert (drag.end_x, drag.end_y) == (400, 500)

    typed = tool_call_to_command("desktop_type", {"text": "Google AI Studio", "target": "Search"})
    assert typed is not None and typed.action == ActionType.TYPE and typed.text == "Google AI Studio"

    hk = tool_call_to_command("desktop_hotkey", {"keys": ["command", "n"], "target": "New note"})
    assert hk is not None and hk.action == ActionType.HOTKEY and hk.keys == ["command", "n"]


def test_live_runner_executes_tasks_sequentially_and_records_timing(tmp_path: Path):
    cfg = _make_config(tmp_path)
    events: list[str] = []
    shots = [
        make_placeholder_screenshot(320, 180, "DESKTOP"),
        make_placeholder_screenshot(320, 180, "MUSIC_OPEN"),
        make_placeholder_screenshot(320, 180, "AFTER_MIN"),
        make_placeholder_screenshot(320, 180, "NOTES_OPEN"),
        make_placeholder_screenshot(320, 180, "NOTES_TYPED"),
    ]
    shot_idx = 0

    def next_shot():
        nonlocal shot_idx
        s = shots[min(shot_idx, len(shots) - 1)]
        shot_idx += 1
        return s

    fake_session = FakeLiveSession(
        turns=[
            [_tool_call_msg("c1", "desktop_click", {"x": 300, "y": 950, "target": "Music icon in Dock"})],
            [_tool_call_msg("c2", "complete_current_task", {"task_name": "Music app", "summary": "Playing song"})],
            [_tool_call_msg("c3", "desktop_type", {"text": "All done", "target": "Notes editor"})],
            [_tool_call_msg("c4", "finish_all_tasks", {"summary": "Music and Notes completed."})],
        ]
    )

    @asynccontextmanager
    async def factory():
        yield fake_session

    class RecordingExecutor(ActionExecutor):
        def execute(self, command: ActionCommand) -> ExecutionOutcome:
            events.append(f"exec:{command.action.value}:{command.target_description}")
            return ExecutionOutcome(executed=True, dry_run=True, message=f"ok {command.action.value}")

    def fake_min(reason: str = "") -> list[str]:
        events.append(f"min:{reason}")
        if "Music" in reason:
            return ["Music"]
        if "final" in reason:
            return ["Notes"]
        return []

    runner = LiveRunner(
        config=cfg,
        executor=RecordingExecutor(dry_run=True),
        screenshot_fn=next_shot,
        sleep_fn=lambda _: None,
        maximize_window_fn=lambda reason="": (events.append(f"max:{reason}") or 1),
        minimize_windows_fn=fake_min,
        restore_and_tile_fn=lambda apps, reason="": (events.append(f"restore:{','.join(apps)}") or len(apps)),
        session_factory=factory,
    )

    summary = runner.run("Open Music, then type All done in Notes")
    assert summary.success is True
    assert len(summary.tracks) == 2
    assert summary.tracks[0].name == "Music app"
    assert summary.tracks[1].name == "Final task"
    assert summary.timing is not None
    assert summary.timing["mode"] == "live"
    assert summary.timing["actions_executed"] == 2
    assert len(summary.timing["per_step"]) == 2
    assert len(summary.timing["per_task"]) == 2
    assert events == [
        "min:initial clean desktop",
        "exec:click:Music icon in Dock",
        "max:after click: Music icon in Dock",
        "min:after Music app",
        "exec:type:Notes editor",
        "min:after final task",
        "restore:Music,Notes",
    ]
    assert summary.run_dir is not None
    saved = json.loads((Path(summary.run_dir) / "run_summary.json").read_text())
    assert saved["timing"]["mode"] == "live"


def test_live_runner_reconnects_after_go_away_and_finishes(tmp_path: Path):
    cfg = _make_config(tmp_path)
    attempt = 0

    @asynccontextmanager
    async def flaky_factory():
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            yield FakeLiveSession(
                turns=[
                    [_tool_call_msg("c1", "desktop_click", {"x": 500, "y": 500, "target": "Open app"})],
                    [SimpleNamespace(go_away=SimpleNamespace(time_left="5s"), server_content=None, tool_call=None)],
                ]
            )
        else:
            yield FakeLiveSession(
                turns=[
                    [_tool_call_msg("c2", "finish_all_tasks", {"summary": "Resumed and finished."})],
                ]
            )

    runner = LiveRunner(
        config=cfg,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120, f"A{attempt}"),
        sleep_fn=lambda _: None,
        maximize_window_fn=lambda reason="": 0,
        minimize_windows_fn=lambda reason="": [],
        restore_and_tile_fn=lambda apps, reason="": 0,
        session_factory=flaky_factory,
    )

    summary = runner.run("Open app and finish")
    assert summary.success is True
    assert attempt == 2
    assert summary.timing is not None
    assert summary.timing["reconnects"] == 1
