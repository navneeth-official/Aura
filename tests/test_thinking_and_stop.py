"""Tests for the strategic thinking module, anti-loop watchdog, observations, natural stop interrupts, and Q&A."""

from __future__ import annotations

import queue
import threading

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.parallel_executor import ParallelExecutor
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    ActionType,
    GoalCheckResult,
    InterruptDecision,
    PostExecutionReflection,
    TaskDecomposition,
    TaskTrack,
    ThoughtDecision,
    ValidationResult,
)
from aura.screen import Screenshot, make_placeholder_screenshot
from aura.session import build_spoken_summary
from aura.voice_io import AlwaysOnVoiceListener, SpeechOutput


def _cfg(**overrides) -> AuraConfig:
    defaults = dict(
        gemini_api_key="test-key",
        transcribe_api_key="test-key",
        vision_api_key="test-key",
        execution_mode="sequential",
        max_retries=0,
        dry_run=True,
        save_artifacts=False,
        action_settle_seconds=0.0,
        always_on_voice=True,
        voice_feedback=True,
        show_subtitles=True,
        enable_thinking=True,
        max_repeat_action_streak=3,
    )
    defaults.update(overrides)
    return AuraConfig(**defaults)


def _img() -> Screenshot:
    return make_placeholder_screenshot(label="TEST")


class _ThinkingTestBrain:
    def __init__(
        self,
        *,
        pre_thought: ThoughtDecision | None = None,
        mid_thought: ThoughtDecision | None = None,
        reflection: PostExecutionReflection | None = None,
        scroll_observations: list[str] | None = None,
        interrupt_decision: InterruptDecision | None = None,
        speak_step: bool = False,
    ) -> None:
        self.pre_thought = pre_thought or ThoughtDecision(
            feasible=True, action="proceed", strategy_summary="ok", spoken_message=""
        )
        self.mid_thought = mid_thought
        self.reflection = reflection or PostExecutionReflection(summary_note="")
        self.scroll_observations = list(scroll_observations or [])
        self.interrupt_decision = interrupt_decision
        self.speak_step = speak_step
        self.decomposed_commands: list[str] = []
        self.mid_think_calls = 0
        self.plan_calls = 0
        self.last_observations_seen_in_interrupt: list[str] | None = None

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        return audio_bytes.decode("utf-8")

    def think_before_execution(self, screenshot, command) -> ThoughtDecision:
        return self.pre_thought

    def think_mid_execution(
        self, screenshot, command, *, completed_steps, observations, recent_actions, reason
    ) -> ThoughtDecision:
        self.mid_think_calls += 1
        assert self.mid_thought is not None
        return self.mid_thought

    def reflect_after_execution(
        self, command, *, success, track_count, total_steps, total_attempts, observations
    ) -> PostExecutionReflection:
        return self.reflection

    def analyze_and_decompose(self, screenshot, command) -> TaskDecomposition:
        self.decomposed_commands.append(command)
        return TaskDecomposition(
            overall_goal=command,
            tracks=[TaskTrack(track_id="t1", name="Steam", goal=command, reasoning="single")],
        )

    def plan_actions(
        self,
        screenshot,
        command,
        *,
        round_number=1,
        completed_steps=None,
        failure_context=None,
        remaining_work=None,
        assigned_zone=None,
    ) -> ActionPlan:
        self.plan_calls += 1
        if self.speak_step:
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(
                        action=ActionType.SPEAK,
                        text="Found Portal 2 for 69 rupees.",
                        target_description="Read out result",
                        reasoning="Answer user aloud",
                    )
                ],
            )
        return ActionPlan(
            overall_goal=command,
            steps=[
                ActionCommand(
                    action=ActionType.SCROLL,
                    x=500,
                    y=500,
                    scroll_amount=-15,
                    target_description="Steam store page",
                    reasoning="Scroll down",
                )
            ],
        )

    def validate_action(self, before, after, command, action, *, step_number=1, total_steps=1) -> ValidationResult:
        obs = self.scroll_observations.pop(0) if self.scroll_observations else None
        return ValidationResult(success=True, reason="Action ran", observation=obs)

    def check_goal_complete(self, screenshot, command, completed_steps) -> GoalCheckResult:
        if self.speak_step and any(s.action == ActionType.SPEAK for s in completed_steps):
            return GoalCheckResult(complete=True, reason="Answered aloud")
        return GoalCheckResult(complete=False, reason="Still searching for Under 100 section", remaining_work=command)

    def plan_interrupt(
        self,
        screenshot,
        interrupt_text,
        *,
        active_track,
        active_completed_steps,
        stack_frames,
        pending_tracks,
        completed_tracks,
        observations=None,
    ) -> InterruptDecision:
        self.last_observations_seen_in_interrupt = list(observations or [])
        assert self.interrupt_decision is not None
        return self.interrupt_decision


def test_natural_mid_task_stop_and_redirect_without_hey_aura() -> None:
    """User's exact phrase without 'Hey Aura' must NOT be dropped while executing."""
    utterances = iter([
        (b"Please stop the execution. Just give me whatever games that you are already seen which are under 100 rupees.", "audio/wav"),
        (b"Search in Chrome instead", "audio/wav"),
        (b"the weather is nice outside today", "audio/wav"),
    ])
    brain = _ThinkingTestBrain()
    listener = AlwaysOnVoiceListener(
        _cfg(),
        brain,
        speaker=SpeechOutput(enabled=False),
        record_utterance_fn=lambda: next(utterances, None),
        record_followup_fn=lambda: None,
    )
    listener.executing_event.set()

    # 1. Exact phrase from user's log -> accepted as interrupt!
    assert listener.process_once() is True
    assert listener.interrupt_event.is_set()
    heard1 = listener.interrupt_queue.get_nowait()
    assert "stop the execution" in heard1.lower()

    # 2. Chrome redirect without "Hey Aura" -> accepted as interrupt!
    listener.interrupt_event.clear()
    assert listener.process_once() is True
    assert listener.interrupt_queue.get_nowait() == "Search in Chrome instead"

    # 3. Unrelated background chatter -> ignored!
    listener.interrupt_event.clear()
    assert listener.process_once() is False
    assert listener.interrupt_queue.empty()


def test_waiting_for_answer_routes_directly_without_wake_phrase() -> None:
    """When Aura's thinking module asks a question, the user's answer goes to answer_queue directly."""
    followups = iter([(b"Search in Chrome for Steam deals under 100", "audio/wav")])
    brain = _ThinkingTestBrain()
    listener = AlwaysOnVoiceListener(
        _cfg(),
        brain,
        speaker=SpeechOutput(enabled=False),
        record_utterance_fn=lambda: None,
        record_followup_fn=lambda: next(followups, None),
    )
    listener.executing_event.set()
    listener.waiting_for_answer_event.set()

    assert listener.process_once() is True
    assert listener.answer_queue.get_nowait() == "Search in Chrome for Steam deals under 100"
    assert listener.interrupt_queue.empty()


def test_pre_thought_asks_user_before_brute_force_and_uses_refined_goal() -> None:
    """Impractical scrolling query asks user BEFORE planning, then uses smart refined_goal on 'yes'."""
    asked: list[str] = []
    brain = _ThinkingTestBrain(
        pre_thought=ThoughtDecision(
            feasible=False,
            action="ask_user",
            strategy_summary="Use Steam price filter or Chrome search instead of scrolling millions of games.",
            spoken_message="Scrolling all of Steam isn't practical. Should I search Chrome for Steam games under 100 rupees instead?",
            question_for_user="Search Chrome instead?",
            refined_goal="Open Chrome and search store.steampowered.com for games under 100 rupees",
            needs_confirmation=True,
        ),
        speak_step=True,
    )
    runner = ParallelExecutor(
        config=_cfg(),
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=_img,
        sleep_fn=lambda _: None,
        minimize_windows_fn=lambda _: [],
        maximize_window_fn=lambda _: 0,
        restore_and_tile_fn=lambda apps, ctx: None,
        ask_user_fn=lambda q: (asked.append(q), "Yes, go ahead")[1],
    )

    summary = runner.run("Find all games under 100 rupees on Steam by scrolling")
    assert len(asked) == 1
    assert "Chrome" in asked[0]
    assert brain.decomposed_commands == ["Open Chrome and search store.steampowered.com for games under 100 rupees"]
    assert summary.success is True


def test_anti_loop_watchdog_stops_repeated_scrolling_and_reports_observations() -> None:
    """Instead of scrolling 43 rounds forever, watchdog stops at streak=3 and speaks observed items."""
    spoken: list[str] = []
    brain = _ThinkingTestBrain(
        scroll_observations=["Portal 2 (₹69)", "Left 4 Dead 2 (₹85)"],
        mid_thought=ThoughtDecision(
            feasible=False,
            action="stop_and_report",
            strategy_summary="Stopped endless scrolling after 3 rounds.",
            spoken_message="I stopped scrolling because Steam has too many games. So far I saw Portal 2 (₹69) and Left 4 Dead 2 (₹85).",
        ),
        reflection=PostExecutionReflection(
            summary_note="Use Steam's Max Price filter or search in Chrome next time."
        ),
    )
    runner = ParallelExecutor(
        config=_cfg(max_repeat_action_streak=3),
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=_img,
        sleep_fn=lambda _: None,
        minimize_windows_fn=lambda _: [],
        maximize_window_fn=lambda _: 0,
        restore_and_tile_fn=lambda apps, ctx: None,
        speak_fn=spoken.append,
    )

    summary = runner.run("Scroll Steam to find all games under 100 rupees")
    assert brain.plan_calls == 3
    assert brain.mid_think_calls == 1
    assert "Portal 2 (₹69)" in summary.observations
    assert "Left 4 Dead 2 (₹85)" in summary.observations
    assert any("Portal 2" in s for s in spoken)
    assert summary.reflection == "Use Steam's Max Price filter or search in Chrome next time."
    spoken_summary = build_spoken_summary(summary)
    assert "Tip for next time" in spoken_summary


def test_stop_all_interrupt_clears_stack_and_reads_observed_items() -> None:
    """When user says stop mid-execution, stop_all=True halts immediately and reads observations aloud."""
    iq: queue.Queue[str] = queue.Queue()
    ie = threading.Event()
    spoken: list[str] = []

    brain = _ThinkingTestBrain(
        scroll_observations=["Half-Life 2 (₹52)"],
        interrupt_decision=InterruptDecision(
            reply_text="Stopping now.",
            stop_all=True,
            resume_current=False,
            spoken_answer="Stopped. Under 100 rupees so far: Half-Life 2 (₹52).",
        ),
    )

    orig_validate = brain.validate_action

    def _validate_and_interrupt(before, after, command, action, *, step_number=1, total_steps=1):
        res = orig_validate(before, after, command, action, step_number=step_number, total_steps=total_steps)
        iq.put("Please stop the execution. Just give me whatever games you already saw under 100 rupees.")
        ie.set()
        return res

    brain.validate_action = _validate_and_interrupt  # type: ignore[method-assign]

    runner = ParallelExecutor(
        config=_cfg(),
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=_img,
        sleep_fn=lambda _: None,
        minimize_windows_fn=lambda _: [],
        maximize_window_fn=lambda _: 0,
        restore_and_tile_fn=lambda apps, ctx: None,
        interrupt_queue=iq,
        interrupt_event=ie,
        speak_fn=spoken.append,
    )

    summary = runner.run("Find games under 100 rupees on Steam")
    assert summary.interrupted is True
    assert brain.last_observations_seen_in_interrupt == ["Half-Life 2 (₹52)"]
    assert any("Half-Life 2" in s for s in spoken)
    assert brain.plan_calls == 1


def test_speak_action_executes_without_os_input() -> None:
    spoken: list[str] = []
    brain = _ThinkingTestBrain(speak_step=True)
    runner = ParallelExecutor(
        config=_cfg(),
        brain=brain,
        executor=ActionExecutor(dry_run=True),
        screenshot_fn=_img,
        sleep_fn=lambda _: None,
        minimize_windows_fn=lambda _: [],
        maximize_window_fn=lambda _: 0,
        restore_and_tile_fn=lambda apps, ctx: None,
        speak_fn=spoken.append,
    )
    summary = runner.run("Read out the cheapest game visible")
    assert summary.success is True
    assert "Found Portal 2 for 69 rupees." in spoken
