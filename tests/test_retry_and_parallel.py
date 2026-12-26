from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import GeminiClient, is_transient_api_error
from aura.parallel_executor import ParallelExecutor
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    ActionType,
    ExecutionOutcome,
    GoalCheckResult,
    TaskDecomposition,
    TaskTrack,
    ValidationResult,
)
from aura.screen import make_placeholder_screenshot


class Fake503Error(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _make_config(
    tmp_path: Path,
    api_max_retries: int = 0,
    execution_mode: str = "sequential",
) -> AuraConfig:
    return AuraConfig(
        gemini_api_key="test",
        transcribe_api_key="test",
        vision_api_key="test",
        max_retries=2,
        action_settle_seconds=0.0,
        runs_dir=tmp_path / "runs",
        dry_run=True,
        save_artifacts=True,
        execution_mode=execution_mode,
        api_max_retries=api_max_retries,
        api_retry_base_seconds=0.01,
        api_retry_max_wait_seconds=0.05,
    )


def test_is_transient_api_error_classification():
    assert is_transient_api_error(Fake503Error(503, "UNAVAILABLE high demand"))
    assert is_transient_api_error(Fake503Error(429, "RESOURCE_EXHAUSTED"))
    assert is_transient_api_error(Fake503Error(504, "DEADLINE_EXCEEDED"))
    assert is_transient_api_error(TimeoutError("request timed out"))
    assert not is_transient_api_error(Fake503Error(401, "UNAUTHENTICATED"))
    assert not is_transient_api_error(ValueError("bad schema"))


def test_call_with_retry_keeps_retrying_503_until_success(tmp_path: Path):
    sleeps: list[float] = []
    client = object.__new__(GeminiClient)
    client.config = _make_config(tmp_path, api_max_retries=0)  # retry indefinitely
    client._sleep_fn = sleeps.append

    attempts = 0

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise Fake503Error(503, "503 UNAVAILABLE. This model is currently experiencing high demand.")
        return "recovered"

    result = client._call_with_retry("validate_action", flaky)
    assert result == "recovered"
    assert attempts == 4
    assert len(sleeps) == 3


def test_call_with_retry_does_not_retry_non_transient_error(tmp_path: Path):
    sleeps: list[float] = []
    client = object.__new__(GeminiClient)
    client.config = _make_config(tmp_path, api_max_retries=0)
    client._sleep_fn = sleeps.append

    with pytest.raises(ValueError, match="bad input"):
        client._call_with_retry("plan_actions", lambda: (_ for _ in ()).throw(ValueError("bad input")))
    assert sleeps == []


class ParallelTestBrain:
    def __init__(self, tracks: list[TaskTrack], barrier: threading.Barrier | None = None) -> None:
        self.tracks = tracks
        self.barrier = barrier
        self.start_order: list[str] = []
        self.lock = threading.Lock()

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        return "Open movie and play Music"

    def analyze_and_decompose(self, screenshot, command: str) -> TaskDecomposition:
        return TaskDecomposition(overall_goal=command, tracks=self.tracks)

    def plan_actions(self, screenshot, command: str, **kwargs) -> ActionPlan:
        with self.lock:
            self.start_order.append(command)
        if self.barrier is not None and kwargs.get("round_number", 1) == 1:
            # Proves both tracks call plan_actions concurrently on initial planning!
            self.barrier.wait(timeout=2.0)
        if "type" in command.lower():
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(action=ActionType.CLICK, x=200, y=200, target_description="Input", reasoning="focus"),
                    ActionCommand(action=ActionType.TYPE, text="Navneet Krishnan", target_description="Input", reasoning="type"),
                ],
            )
        return ActionPlan(
            overall_goal=command,
            steps=[
                ActionCommand(action=ActionType.CLICK, x=500, y=500, target_description=command, reasoning="act"),
            ],
        )

    def validate_action(self, before, after, command: str, action: ActionCommand, **kwargs) -> ValidationResult:
        return ValidationResult(success=True, reason=f"ok: {action.action.value}")

    def check_goal_complete(self, screenshot, command: str, completed_steps: list[ActionCommand]) -> GoalCheckResult:
        return GoalCheckResult(complete=True, reason="track complete")


class OverlapCheckingExecutor(ActionExecutor):
    def __init__(self) -> None:
        super().__init__(dry_run=True)
        self._guard = threading.Lock()
        self.active = 0
        self.max_concurrent_input = 0
        self.events: list[str] = []

    def execute(self, command: ActionCommand) -> ExecutionOutcome:
        with self._guard:
            self.active += 1
            self.max_concurrent_input = max(self.max_concurrent_input, self.active)
            self.events.append(f"start:{command.action.value}:{command.target_description}")
        try:
            time.sleep(0.03)
            return ExecutionOutcome(executed=True, dry_run=True, message=f"executed {command.action.value}")
        finally:
            with self._guard:
                self.events.append(f"end:{command.action.value}:{command.target_description}")
                self.active -= 1


def test_parallel_executor_runs_ai_concurrently_and_serializes_input(tmp_path: Path):
    cfg = _make_config(tmp_path, execution_mode="parallel")
    barrier = threading.Barrier(2)
    tracks = [
        TaskTrack(track_id="track_1", name="Movie", goal="Open movie", reasoning="independent"),
        TaskTrack(track_id="track_2", name="Music", goal="Type music query", reasoning="independent"),
    ]
    brain = ParallelTestBrain(tracks, barrier=barrier)
    executor = OverlapCheckingExecutor()
    runner = ParallelExecutor(
        config=cfg,
        brain=brain,
        executor=executor,
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = runner.run("Open movie and type music query")
    assert summary.success is True
    assert len(summary.tracks) == 2
    assert executor.max_concurrent_input == 1  # OS input is strictly serialized!
    # Verify click -> type from track_2 stayed unbroken (no track_1 event interleaved between them)
    click_idx = executor.events.index("start:click:Input")
    type_end_idx = executor.events.index("end:type:Input")
    assert type_end_idx == click_idx + 3

    run_path = Path(summary.run_dir)
    assert (run_path / "decomposition.json").is_file()
    assert (run_path / "tracks" / "track_1" / "run_summary.json").is_file()
    assert (run_path / "tracks" / "track_2" / "run_summary.json").is_file()
    saved = json.loads((run_path / "run_summary.json").read_text())
    assert len(saved["tracks"]) == 2


def test_parallel_executor_respects_depends_on_ordering(tmp_path: Path):
    cfg = _make_config(tmp_path, execution_mode="parallel")
    tracks = [
        TaskTrack(track_id="track_1", name="First", goal="First task", reasoning="prerequisite"),
        TaskTrack(
            track_id="track_2",
            name="Second",
            goal="Second task",
            depends_on=["track_1"],
            reasoning="needs track_1 first",
        ),
    ]
    brain = ParallelTestBrain(tracks, barrier=None)
    runner = ParallelExecutor(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = runner.run("Do first then second")
    assert summary.success is True
    assert brain.start_order == ["First task", "Second task"]


def test_parallel_executor_global_audit_spawns_followup_and_tiles(tmp_path: Path):
    cfg = _make_config(tmp_path, execution_mode="parallel")
    tile_calls: list[str] = []

    class FollowupBrain(ParallelTestBrain):
        def __init__(self) -> None:
            super().__init__(
                tracks=[
                    TaskTrack(track_id="track_1", name="Movie", goal="Open movie", reasoning="independent"),
                    TaskTrack(track_id="track_2", name="Music", goal="Open music", reasoning="independent"),
                ]
            )
            self.global_checks = 0

        def check_goal_complete(self, screenshot, command: str, completed_steps: list[ActionCommand]) -> GoalCheckResult:
            # Track-level checks pass immediately; first GLOBAL check catches missing clause
            if "Open movie and open music and play song" in command:
                self.global_checks += 1
                if self.global_checks == 1:
                    return GoalCheckResult(
                        complete=False,
                        reason="Song not played yet",
                        remaining_work="Play the first song in Music",
                    )
            return GoalCheckResult(complete=True, reason="All done")

    brain = FollowupBrain()
    runner = ParallelExecutor(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
        window_layout_fn=lambda reason="": (tile_calls.append(reason) or 2),
    )

    summary = runner.run("Open movie and open music and play song")
    assert summary.success is True
    assert len(summary.tracks) == 3
    assert summary.tracks[2].track_id == "track_followup"
    assert summary.global_goal_check_file is not None
    assert "initial desktop setup" in tile_calls
    assert "final global audit" in tile_calls


def test_sequential_mode_completes_minimizes_each_task_and_tiles_all_at_end(tmp_path: Path):
    cfg = _make_config(tmp_path)  # default execution_mode="sequential"
    assert cfg.execution_mode == "sequential"

    events: list[str] = []
    seen_zones: list = []

    class SequentialBrain:
        def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
            return "Open Mail and send email, then open Music and play song"

        def analyze_and_decompose(self, screenshot, command: str) -> TaskDecomposition:
            return TaskDecomposition(
                overall_goal=command,
                tracks=[
                    TaskTrack(track_id="track_1", name="Mail", goal="Open Mail and type recipient", reasoning="app 1"),
                    TaskTrack(track_id="track_2", name="Music", goal="Open Music and play song", depends_on=["track_1"], reasoning="app 2"),
                ],
            )

        def plan_actions(self, screenshot, command: str, **kwargs) -> ActionPlan:
            seen_zones.append(kwargs.get("assigned_zone"))
            if "Mail" in command:
                return ActionPlan(
                    overall_goal=command,
                    steps=[
                        ActionCommand(action=ActionType.CLICK, x=100, y=950, target_description="Mail icon in Dock", reasoning="launch"),
                        ActionCommand(action=ActionType.TYPE, text="a@b.com", target_description="To field", reasoning="recipient"),
                    ],
                )
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(action=ActionType.CLICK, x=200, y=950, target_description="Music icon in Dock", reasoning="launch"),
                ],
            )

        def validate_action(self, before, after, command: str, action: ActionCommand, **kwargs) -> ValidationResult:
            return ValidationResult(success=True, reason="ok")

        def check_goal_complete(self, screenshot, command: str, completed_steps: list[ActionCommand]) -> GoalCheckResult:
            return GoalCheckResult(complete=True, reason="task complete")

    class RecordingExecutor(ActionExecutor):
        def execute(self, command: ActionCommand) -> ExecutionOutcome:
            events.append(f"exec:{command.action.value}:{command.target_description}")
            return ExecutionOutcome(executed=True, dry_run=True, message="ok")

    def fake_maximize(reason: str = "") -> int:
        events.append(f"maximize:{reason}")
        return 1

    def fake_minimize(reason: str = "") -> list[str]:
        events.append(f"minimize:{reason}")
        if "track_1" in reason:
            return ["Mail"]
        if "track_2" in reason:
            return ["Music"]
        return []

    def fake_restore(apps: list[str], reason: str = "") -> int:
        events.append(f"restore:{','.join(apps)}")
        return len(apps)

    def forbidden_mid_tile(reason: str = "") -> int:
        raise AssertionError(f"Mid-task tiling should NOT run in sequential mode: {reason}")

    runner = ParallelExecutor(
        config=cfg,
        brain=SequentialBrain(),
        executor=RecordingExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
        window_layout_fn=forbidden_mid_tile,
        maximize_window_fn=fake_maximize,
        minimize_windows_fn=fake_minimize,
        restore_and_tile_fn=fake_restore,
    )

    summary = runner.run("Open Mail and send email, then open Music and play song")
    assert summary.success is True
    assert len(summary.tracks) == 2
    assert all(zone is None for zone in seen_zones)

    # Strict ordering: clean start -> Mail full task (maximize after Dock launch) -> minimize Mail -> Music -> minimize Music -> restore & tile [Mail, Music]
    assert events == [
        "minimize:initial clean desktop",
        "exec:click:Mail icon in Dock",
        "maximize:after click: Mail icon in Dock",
        "exec:type:To field",
        "minimize:after track_1 (Mail)",
        "exec:click:Music icon in Dock",
        "maximize:after click: Music icon in Dock",
        "minimize:after track_2 (Music)",
        "restore:Mail,Music",
    ]


def test_sequential_mode_stops_before_next_task_on_failure(tmp_path: Path):
    cfg = _make_config(tmp_path)  # default execution_mode="sequential"
    started: list[str] = []
    restored: list[list[str]] = []

    class FailingFirstBrain:
        def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
            return "Mail then Music"

        def analyze_and_decompose(self, screenshot, command: str) -> TaskDecomposition:
            return TaskDecomposition(
                overall_goal=command,
                tracks=[
                    TaskTrack(track_id="track_1", name="Mail", goal="Send mail", reasoning="first"),
                    TaskTrack(track_id="track_2", name="Music", goal="Play music", depends_on=["track_1"], reasoning="second"),
                ],
            )

        def plan_actions(self, screenshot, command: str, **kwargs) -> ActionPlan:
            started.append(command)
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(
                        action=ActionType.CANNOT_COMPLETE,
                        failure_category="insufficient_info",
                        target_description="Mail",
                        reasoning="Missing recipient address",
                    )
                ],
            )

        def validate_action(self, before, after, command: str, action: ActionCommand, **kwargs) -> ValidationResult:
            return ValidationResult(success=False, reason="fail")

        def check_goal_complete(self, screenshot, command: str, completed_steps: list[ActionCommand]) -> GoalCheckResult:
            return GoalCheckResult(complete=False, reason="not done")

    runner = ParallelExecutor(
        config=cfg,
        brain=FailingFirstBrain(),
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
        maximize_window_fn=lambda reason="": 0,
        minimize_windows_fn=lambda reason="": [],
        restore_and_tile_fn=lambda apps, reason="": (restored.append(apps) or 0),
    )

    summary = runner.run("Send mail then play music")
    assert summary.success is False
    assert started == ["Send mail"]  # NEVER started Music!
    assert restored == []
    assert summary.tracks[0].success is False
    assert summary.tracks[1].success is False
    assert "Not started" in summary.tracks[1].final_message


def test_call_with_retry_respects_api_concurrency_semaphore(tmp_path: Path):
    client = object.__new__(GeminiClient)
    client.config = _make_config(tmp_path)
    client._sleep_fn = lambda _: None
    client._api_semaphore = threading.Semaphore(2)

    guard = threading.Lock()
    active = 0
    max_active = 0

    def slow_call():
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return "ok"

    threads = [
        threading.Thread(target=lambda: client._call_with_retry("plan_actions", slow_call))
        for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)

    assert max_active == 2


