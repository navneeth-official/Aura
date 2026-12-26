from __future__ import annotations

import json
from pathlib import Path

from aura.agent import AuraAgent
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import MockGeminiClient
from aura.schemas import ActionCommand, ActionType, ValidationResult
from aura.screen import make_placeholder_screenshot


class ScriptedBrain:
    def __init__(self, actions: list[ActionCommand], validations: list[ValidationResult]) -> None:
        self.actions = actions
        self.validations = validations
        self.plan_calls: list[dict] = []
        self.validate_calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        return "Open settings"

    def plan_action(
        self,
        screenshot,
        command: str,
        *,
        attempt: int = 1,
        previous_action: ActionCommand | None = None,
        previous_validation: ValidationResult | None = None,
    ) -> ActionCommand:
        self.plan_calls.append(
            {
                "attempt": attempt,
                "command": command,
                "previous_action": previous_action,
                "previous_validation": previous_validation,
            }
        )
        return self.actions[attempt - 1]

    def validate_action(self, before, after, command: str, action: ActionCommand) -> ValidationResult:
        res = self.validations[self.validate_calls]
        self.validate_calls += 1
        return res


def _make_config(tmp_path: Path, max_retries: int = 3) -> AuraConfig:
    return AuraConfig(
        gemini_api_key="test",
        transcribe_api_key="test",
        vision_api_key="test",
        max_retries=max_retries,
        action_settle_seconds=0.0,
        runs_dir=tmp_path / "runs",
        dry_run=True,
        save_artifacts=True,
    )


def test_agent_succeeds_on_first_attempt_and_writes_artifacts(tmp_path: Path):
    cfg = _make_config(tmp_path)
    agent = AuraAgent(
        config=cfg,
        brain=MockGeminiClient(fail_first_validation=False),
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1280, 720)),
        screenshot_fn=lambda: make_placeholder_screenshot(320, 180),
        sleep_fn=lambda _: None,
    )
    summary = agent.run_from_audio(b"fake-wav", mime_type="audio/wav")

    assert summary.success is True
    assert summary.transcript == "Click the center button"
    assert len(summary.attempts) == 1
    assert summary.run_dir is not None

    run_path = Path(summary.run_dir)
    assert (run_path / "transcript.txt").read_text().strip() == "Click the center button"
    assert (run_path / "attempt_1_before.png").is_file()
    assert (run_path / "attempt_1_after.png").is_file()
    assert (run_path / "attempt_1_action.json").is_file()
    assert (run_path / "attempt_1_validation.json").is_file()
    assert json.loads((run_path / "run_summary.json").read_text())["success"] is True


def test_agent_retries_with_feedback_then_succeeds(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=3)
    action1 = ActionCommand(
        action=ActionType.CLICK,
        x=400,
        y=300,
        target_description="Gear icon (slightly off)",
        reasoning="First try",
    )
    action2 = ActionCommand(
        action=ActionType.CLICK,
        x=410,
        y=320,
        target_description="Gear icon (adjusted)",
        reasoning="Adjusted per feedback",
    )
    brain = ScriptedBrain(
        actions=[action1, action2],
        validations=[
            ValidationResult(success=False, reason="Missed icon", suggestion="Move down-right slightly"),
            ValidationResult(success=True, reason="Settings dialog opened"),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1000, 1000)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = agent.run("Open settings")
    assert summary.success is True
    assert len(summary.attempts) == 2
    assert brain.plan_calls[0]["previous_validation"] is None
    assert brain.plan_calls[1]["previous_action"] == action1
    assert brain.plan_calls[1]["previous_validation"].suggestion == "Move down-right slightly"


def test_agent_exhausts_max_retries(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=2)
    agent = AuraAgent(
        config=cfg,
        brain=ScriptedBrain(
            actions=[
                ActionCommand(action=ActionType.CLICK, x=100, y=100, target_description="A", reasoning="try 1"),
                ActionCommand(action=ActionType.CLICK, x=110, y=110, target_description="B", reasoning="try 2"),
            ],
            validations=[
                ValidationResult(success=False, reason="Still closed"),
                ValidationResult(success=False, reason="Still closed again"),
            ],
        ),
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1000, 1000)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    summary = agent.run("Open settings")
    assert summary.success is False
    assert len(summary.attempts) == 2
    assert "Failed after 2 attempt(s)" in summary.final_message


def test_agent_early_exit_on_done_and_cannot_complete(tmp_path: Path):
    cfg = _make_config(tmp_path)

    done_agent = AuraAgent(
        config=cfg,
        brain=ScriptedBrain(
            actions=[ActionCommand(action=ActionType.DONE, target_description="Screen", reasoning="Already open")],
            validations=[],
        ),
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    done_summary = done_agent.run("Open settings")
    assert done_summary.success is True
    assert done_summary.attempts[0].validation is None

    blocked_agent = AuraAgent(
        config=cfg,
        brain=ScriptedBrain(
            actions=[
                ActionCommand(
                    action=ActionType.CANNOT_COMPLETE,
                    target_description="Screen",
                    reasoning="Settings icon not visible",
                )
            ],
            validations=[],
        ),
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    blocked_summary = blocked_agent.run("Open settings")
    assert blocked_summary.success is False
    assert "Cannot complete" in blocked_summary.final_message
