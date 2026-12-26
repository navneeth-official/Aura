from __future__ import annotations

import json
from pathlib import Path

from aura.agent import AuraAgent
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import MockGeminiClient
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    ActionType,
    FailureContext,
    GoalCheckResult,
    ValidationResult,
)
from aura.screen import make_placeholder_screenshot


class ScriptedMultiStepBrain:
    def __init__(
        self,
        plans: list[ActionPlan],
        validations: list[ValidationResult],
        goal_checks: list[GoalCheckResult] | None = None,
    ) -> None:
        self.plans = plans
        self.validations = validations
        self.goal_checks = goal_checks
        self.plan_calls: list[dict] = []
        self.validate_calls: list[dict] = []
        self.goal_check_calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        return "Click the chat box and type Navneet Krishnan"

    def plan_actions(
        self,
        screenshot,
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,
        assigned_zone=None,
    ) -> ActionPlan:
        self.plan_calls.append(
            {
                "round_number": round_number,
                "command": command,
                "completed_steps": list(completed_steps) if completed_steps else [],
                "failure_context": failure_context,
                "remaining_work": remaining_work,
                "assigned_zone": assigned_zone,
            }
        )
        return self.plans[round_number - 1]

    def validate_action(
        self,
        before,
        after,
        command: str,
        action: ActionCommand,
        *,
        step_number: int = 1,
        total_steps: int = 1,
    ) -> ValidationResult:
        idx = len(self.validate_calls)
        self.validate_calls.append(
            {
                "action": action,
                "step_number": step_number,
                "total_steps": total_steps,
            }
        )
        return self.validations[idx]

    def check_goal_complete(
        self,
        screenshot,
        command: str,
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult:
        if self.goal_checks is None:
            return GoalCheckResult(complete=True, reason="Scripted default: complete")
        res = self.goal_checks[self.goal_check_calls]
        self.goal_check_calls += 1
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


def test_agent_executes_all_subtasks_and_saves_artifacts(tmp_path: Path):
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
    assert len(summary.completed_steps) == 2
    assert [s.action for s in summary.completed_steps] == [ActionType.CLICK, ActionType.TYPE]
    assert len(summary.attempts) == 2
    assert summary.run_dir is not None

    run_path = Path(summary.run_dir)
    assert (run_path / "transcript.txt").is_file()
    assert (run_path / "round_1_plan.json").is_file()
    assert (run_path / "round_1_step_1_action.json").is_file()
    assert (run_path / "round_1_step_1_validation.json").is_file()
    assert (run_path / "round_1_step_2_action.json").is_file()
    assert (run_path / "round_1_step_2_validation.json").is_file()
    assert json.loads((run_path / "run_summary.json").read_text())["success"] is True


def test_agent_replans_from_failed_subtask_without_repeating_completed(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=3)
    step_click = ActionCommand(
        action=ActionType.CLICK, x=600, y=900, target_description="Chat input", reasoning="Focus chat"
    )
    step_type = ActionCommand(
        action=ActionType.TYPE,
        text="Navneet Krishnan",
        target_description="Chat input",
        reasoning="Type name",
    )
    step_enter = ActionCommand(
        action=ActionType.PRESS, key="enter", target_description="Chat input", reasoning="Send message"
    )
    step_type_retry = ActionCommand(
        action=ActionType.TYPE,
        text="Navneet Krishnan",
        target_description="Chat input (retry)",
        reasoning="Retry typing name",
    )

    brain = ScriptedMultiStepBrain(
        plans=[
            ActionPlan(overall_goal="Focus, type, send", steps=[step_click, step_type, step_enter]),
            ActionPlan(overall_goal="Finish typing and send", steps=[step_type_retry, step_enter]),
        ],
        validations=[
            ValidationResult(success=True, reason="Chat box focused"),
            ValidationResult(success=False, reason="Text missing", suggestion="Type again"),
            ValidationResult(success=True, reason="Text visible in chat box"),
            ValidationResult(success=True, reason="Message sent"),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1000, 1000)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = agent.run("Type Navneet Krishnan in chat and send")
    assert summary.success is True
    # Completed: click (round 1) + type_retry (round 2) + enter (round 2)
    assert [s.action for s in summary.completed_steps] == [
        ActionType.CLICK,
        ActionType.TYPE,
        ActionType.PRESS,
    ]
    # Round 1 stopped at step 2, so step 3 (enter) was NOT run before replanning
    assert len(summary.attempts) == 4
    replan_call = brain.plan_calls[1]
    assert replan_call["completed_steps"] == [step_click]
    assert replan_call["failure_context"].failed_step == step_type
    assert replan_call["failure_context"].remaining_steps == [step_enter]
    assert replan_call["failure_context"].validation.suggestion == "Type again"


def test_agent_exhausts_max_retries_on_repeated_failure(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=2)
    step = ActionCommand(action=ActionType.CLICK, x=100, y=100, target_description="A", reasoning="try")
    agent = AuraAgent(
        config=cfg,
        brain=ScriptedMultiStepBrain(
            plans=[
                ActionPlan(overall_goal="Click A", steps=[step]),
                ActionPlan(overall_goal="Retry A", steps=[step]),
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
    summary = agent.run("Click A")
    assert summary.success is False
    assert len(summary.attempts) == 2
    assert "Failed at round 2" in summary.final_message


def test_agent_handles_many_subtasks_without_limit(tmp_path: Path):
    cfg = _make_config(tmp_path)
    steps = [
        ActionCommand(action=ActionType.CLICK, x=100, y=100 + i * 20, target_description=f"Item {i}", reasoning="step")
        for i in range(8)
    ]
    agent = AuraAgent(
        config=cfg,
        brain=ScriptedMultiStepBrain(
            plans=[ActionPlan(overall_goal="8 sequential clicks", steps=steps)],
            validations=[ValidationResult(success=True, reason=f"Step {i} ok") for i in range(8)],
        ),
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1000, 1000)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    summary = agent.run("Click all 8 items in order")
    assert summary.success is True
    assert len(summary.completed_steps) == 8
    assert len(summary.attempts) == 8


def test_agent_early_exit_on_done_and_cannot_complete(tmp_path: Path):
    cfg = _make_config(tmp_path)

    done_agent = AuraAgent(
        config=cfg,
        brain=ScriptedMultiStepBrain(
            plans=[
                ActionPlan(
                    overall_goal="Already done",
                    steps=[ActionCommand(action=ActionType.DONE, target_description="Screen", reasoning="Already open")],
                )
            ],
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
        brain=ScriptedMultiStepBrain(
            plans=[
                ActionPlan(
                    overall_goal="Blocked",
                    steps=[
                        ActionCommand(
                            action=ActionType.CANNOT_COMPLETE,
                            target_description="Screen",
                            reasoning="Settings icon not visible",
                        )
                    ],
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


def test_agent_regrounds_for_needs_fresh_screen_without_counting_failure(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=1)
    open_chrome = ActionCommand(
        action=ActionType.CLICK,
        x=500,
        y=950,
        target_description="Chrome dock icon",
        reasoning="Open Chrome",
    )
    click_profile_ungrounded = ActionCommand(
        action=ActionType.CLICK,
        target_description="Navneet Krishnan profile",
        reasoning="Profile picker opens after launching Chrome",
        needs_fresh_screen=True,
    )
    click_profile_grounded = ActionCommand(
        action=ActionType.CLICK,
        x=420,
        y=510,
        target_description="Navneet Krishnan profile",
        reasoning="Click visible profile card",
    )
    brain = ScriptedMultiStepBrain(
        plans=[
            ActionPlan(
                overall_goal="Open Chrome and click profile",
                steps=[open_chrome, click_profile_ungrounded],
            ),
            ActionPlan(
                overall_goal="Click profile on newly opened Chrome picker",
                steps=[click_profile_grounded],
            ),
        ],
        validations=[
            ValidationResult(success=True, reason="Chrome profile picker opened"),
            ValidationResult(success=True, reason="Navneet Krishnan profile opened"),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1440, 900)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = agent.run("Open Chrome from the dock and click Navneet Krishnan profile")
    assert summary.success is True
    assert len(summary.completed_steps) == 2
    assert summary.completed_steps[0] == open_chrome
    assert summary.completed_steps[1] == click_profile_grounded
    # Even with max_retries=1, the screen transition reground succeeded without counting as a failure
    assert brain.plan_calls[1]["failure_context"] is None
    assert brain.plan_calls[1]["completed_steps"] == [open_chrome]


def test_agent_continues_when_goal_check_finds_remaining_work(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=1)
    open_video = ActionCommand(
        action=ActionType.DOUBLE_CLICK,
        x=300,
        y=483,
        target_description="Cosmic Samson movie",
        reasoning="Open video",
    )
    open_music = ActionCommand(
        action=ActionType.CLICK,
        x=700,
        y=950,
        target_description="Music app dock icon",
        reasoning="Open Music app",
    )
    play_album = ActionCommand(
        action=ActionType.CLICK,
        x=250,
        y=300,
        target_description="First album play button",
        reasoning="Play first album",
    )
    brain = ScriptedMultiStepBrain(
        plans=[
            # Round 1 under-plans only step 1
            ActionPlan(overall_goal="Open video, open Music, play album", steps=[open_video]),
            # Round 2 finishes remaining steps after goal check catches them
            ActionPlan(overall_goal="Open Music and play first album", steps=[open_music, play_album]),
        ],
        validations=[
            ValidationResult(success=True, reason="Elmedia opened video"),
            ValidationResult(success=True, reason="Music app opened"),
            ValidationResult(success=True, reason="First album playing"),
        ],
        goal_checks=[
            GoalCheckResult(
                complete=False,
                reason="Only the video was opened.",
                remaining_work="Click the Music app from the Dock and play the first album.",
            ),
            GoalCheckResult(
                complete=True,
                reason="Video opened, Music opened, and first album is playing.",
            ),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1920, 1080)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )

    summary = agent.run("Open Cosmic Samson video, then click Music app from Dock and play first album")
    assert summary.success is True
    assert summary.completed_steps == [open_video, open_music, play_album]
    assert brain.goal_check_calls == 2
    assert "Music app" in brain.plan_calls[1]["remaining_work"]
    assert brain.plan_calls[1]["completed_steps"] == [open_video]
    assert (Path(summary.run_dir) / "round_1_goal_check.json").is_file()
    assert (Path(summary.run_dir) / "round_2_goal_check.json").is_file()


def test_agent_unlimited_retries_recovers_after_many_failures(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=0)
    click_store = ActionCommand(
        action=ActionType.CLICK,
        x=87,
        y=72,
        target_description="STORE tab",
        reasoning="Try clicking STORE tab",
    )
    click_store_fixed = ActionCommand(
        action=ActionType.CLICK,
        x=55,
        y=72,
        target_description="STORE tab",
        reasoning="Adjusted left per suggestion",
    )
    brain = ScriptedMultiStepBrain(
        plans=[
            ActionPlan(overall_goal="Open STORE", steps=[click_store]),
            ActionPlan(overall_goal="Open STORE", steps=[click_store]),
            ActionPlan(overall_goal="Open STORE", steps=[click_store]),
            ActionPlan(overall_goal="Open STORE", steps=[click_store]),
            ActionPlan(overall_goal="Open STORE", steps=[click_store_fixed]),
        ],
        validations=[
            ValidationResult(success=False, reason="Missed 1"),
            ValidationResult(success=False, reason="Missed 2"),
            ValidationResult(success=False, reason="Missed 3"),
            ValidationResult(success=False, reason="Missed 4"),
            ValidationResult(success=True, reason="STORE tab opened"),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1920, 1080)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    summary = agent.run("Open STORE tab")
    assert summary.success is True
    assert len(summary.attempts) == 5


def test_agent_cannot_complete_reports_failure_category(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=0)
    blocked_agent = AuraAgent(
        config=cfg,
        brain=ScriptedMultiStepBrain(
            plans=[
                ActionPlan(
                    overall_goal="Send message",
                    steps=[
                        ActionCommand(
                            action=ActionType.CANNOT_COMPLETE,
                            failure_category="insufficient_info",
                            target_description="Chat",
                            reasoning="User did not specify which contact to message",
                        )
                    ],
                )
            ],
            validations=[],
        ),
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    summary = blocked_agent.run("Send a message")
    assert summary.success is False
    assert "insufficient_info" in summary.final_message


def test_agent_regrounds_when_screen_state_changes_during_planning(tmp_path: Path):
    import threading
    from aura.agent import ScreenState

    cfg = _make_config(tmp_path, max_retries=0)
    lock = threading.Lock()
    state = ScreenState(version=0)
    stale_click = ActionCommand(
        action=ActionType.CLICK, x=286, y=381, target_description="Music item", reasoning="stale"
    )
    fresh_click = ActionCommand(
        action=ActionType.CLICK, x=300, y=400, target_description="Fresh Music item", reasoning="fresh"
    )

    class MutatingBrain(ScriptedMultiStepBrain):
        def plan_actions(self, screenshot, command: str, *, round_number: int = 1, **kwargs):
            if round_number == 1:
                # Simulate another parallel track mutating the desktop while we were planning
                state.bump()
            return super().plan_actions(screenshot, command, round_number=round_number, **kwargs)

    brain = MutatingBrain(
        plans=[
            ActionPlan(overall_goal="Click Music", steps=[stale_click]),
            ActionPlan(overall_goal="Click Music", steps=[fresh_click]),
        ],
        validations=[ValidationResult(success=True, reason="Clicked fresh Music item")],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1920, 1080)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
        input_lock=lock,
        screen_state=state,
    )
    summary = agent.run("Click Music item")
    assert summary.success is True
    # Stale click was skipped without executing!
    assert len(summary.attempts) == 1
    assert summary.completed_steps == [fresh_click]


def test_should_tile_after_only_triggers_on_window_events():
    from aura.agent import _should_tile_after

    assert _should_tile_after(
        ActionCommand(action=ActionType.CLICK, x=10, y=10, target_description="Mail app icon in the Dock", reasoning="open")
    )
    assert _should_tile_after(
        ActionCommand(action=ActionType.HOTKEY, keys=["command", "n"], target_description="Mail", reasoning="new message")
    )
    assert _should_tile_after(
        ActionCommand(action=ActionType.CLICK, x=10, y=10, target_description="Compose button", reasoning="compose mail")
    )
    assert _should_tile_after(
        ActionCommand(action=ActionType.DOUBLE_CLICK, x=10, y=10, target_description="Third photo", reasoning="open photo")
    )
    assert not _should_tile_after(
        ActionCommand(action=ActionType.CLICK, x=10, y=10, target_description="Dismiss context menu by clicking elsewhere", reasoning="dismiss")
    )
    assert not _should_tile_after(
        ActionCommand(action=ActionType.CLICK, x=10, y=10, target_description="Movies tab in Apple TV sidebar", reasoning="switch tab")
    )
    assert not _should_tile_after(
        ActionCommand(action=ActionType.CLICK, x=10, y=10, target_description="To field input", reasoning="focus")
    )


def test_agent_retries_ambiguous_screenshot_before_succeeding(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=0)
    layout_calls: list[str] = []
    click_mail = ActionCommand(
        action=ActionType.CLICK, x=400, y=500, target_description="Send button", reasoning="Send email"
    )
    brain = ScriptedMultiStepBrain(
        plans=[
            ActionPlan(
                overall_goal="Send email",
                steps=[
                    ActionCommand(
                        action=ActionType.CANNOT_COMPLETE,
                        failure_category="ambiguous_screenshot",
                        target_description="Screen",
                        reasoning="Popup partially overlapped button",
                    )
                ],
            ),
            ActionPlan(overall_goal="Send email", steps=[click_mail]),
        ],
        validations=[ValidationResult(success=True, reason="Email sent")],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1440, 900)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
        window_layout_fn=lambda reason="": (layout_calls.append(reason) or 1),
    )
    summary = agent.run("Send the email")
    assert summary.success is True
    assert layout_calls == ["ambiguity retry"]
    assert summary.completed_steps == [click_mail]


def test_agent_regrounds_after_scroll_before_pointer_click(tmp_path: Path):
    cfg = _make_config(tmp_path, max_retries=0)
    scroll_step = ActionCommand(
        action=ActionType.SCROLL,
        x=600,
        y=500,
        scroll_amount=-5,
        target_description="Music library list",
        reasoning="Scroll down to reveal songs",
    )
    stale_click_after_scroll = ActionCommand(
        action=ActionType.CLICK,
        x=600,
        y=650,
        target_description="12th song (guessed pre-scroll)",
        reasoning="Click song after scrolling",
    )
    fresh_click_after_scroll = ActionCommand(
        action=ActionType.CLICK,
        x=420,
        y=580,
        target_description="12th song (grounded post-scroll)",
        reasoning="Click exact visible song on scrolled screenshot",
    )
    brain = ScriptedMultiStepBrain(
        plans=[
            ActionPlan(overall_goal="Scroll and click song", steps=[scroll_step, stale_click_after_scroll]),
            ActionPlan(overall_goal="Click song on scrolled screen", steps=[fresh_click_after_scroll]),
        ],
        validations=[
            ValidationResult(success=True, reason="Scrolled list down"),
            ValidationResult(success=True, reason="Clicked 12th song"),
        ],
    )
    agent = AuraAgent(
        config=cfg,
        brain=brain,
        executor=ActionExecutor(dry_run=True, fallback_screen_size=(1440, 900)),
        screenshot_fn=lambda: make_placeholder_screenshot(200, 120),
        sleep_fn=lambda _: None,
    )
    summary = agent.run("Scroll down and click the 12th song")
    assert summary.success is True
    assert summary.completed_steps == [scroll_step, fresh_click_after_scroll]
    # Round 2 re-planned cleanly on scrolled screenshot without counting a failure
    assert brain.plan_calls[1]["failure_context"] is None
    assert brain.plan_calls[1]["completed_steps"] == [scroll_step]






