"""Tests for recursive mid-execution interrupts, always-on voice listener, TTS summaries, and desktop subtitles."""

from __future__ import annotations

import queue
import threading
from typing import Callable

from PIL import Image

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain
from aura.parallel_executor import ParallelExecutor
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    GoalCheckResult,
    InterruptDecision,
    RunSummary,
    TaskDecomposition,
    TaskTrack,
    TrackGoalUpdate,
    TrackSummary,
    ValidationResult,
)
from aura.screen import Screenshot, make_placeholder_screenshot
from aura.session import build_spoken_summary, run_continuous_session
from aura.subtitle import SubtitleOverlay
from aura.voice_io import AlwaysOnVoiceListener, SpeechOutput


def _cfg() -> AuraConfig:
    return AuraConfig(
        gemini_api_key="test-key",
        transcribe_api_key="test-key",
        vision_api_key="test-key",
        execution_mode="sequential",
        max_retries=2,
        dry_run=True,
        save_artifacts=False,
        action_settle_seconds=0.0,
        always_on_voice=True,
        voice_feedback=True,
        show_subtitles=True,
    )


def _img() -> Screenshot:
    return make_placeholder_screenshot(label="TEST")


class _ScriptedInterruptBrain(AuraBrain):
    """Deterministic brain for testing pending updates, preemption, compound, and nested recursive interrupts."""

    def __init__(
        self,
        tracks: list[TaskTrack],
        *,
        on_execute_step: Callable[[str, int], None] | None = None,
        interrupt_router: Callable[[str, TaskTrack, list[TaskTrack], list[TaskTrack]], InterruptDecision] | None = None,
        multi_step_goals: dict[str, list[ActionCommand]] | None = None,
    ) -> None:
        self._tracks = tracks
        self._on_execute_step = on_execute_step
        self._interrupt_router = interrupt_router
        self._multi_step_goals = multi_step_goals or {}
        self.planned_goals: list[str] = []
        self.executed_steps: list[tuple[str, str]] = []
        self.interrupt_calls: list[str] = []
        self._goal_step_index: dict[str, int] = {}

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        return audio_bytes.decode("utf-8")

    def analyze_and_decompose(self, screenshot: Screenshot, command: str) -> TaskDecomposition:
        return TaskDecomposition(overall_goal=command, tracks=list(self._tracks))

    def plan_actions(
        self,
        screenshot: Screenshot,
        user_command: str,
        *,
        round_number: int = 1,
        completed_steps=None,
        failure_context=None,
        remaining_work=None,
        assigned_zone=None,
    ) -> ActionPlan:
        self.planned_goals.append(user_command)
        done = len(completed_steps or [])
        if user_command in self._multi_step_goals:
            remaining = self._multi_step_goals[user_command][done:]
            return ActionPlan(overall_goal=user_command, steps=remaining)
        return ActionPlan(
            overall_goal=user_command,
            steps=[
                ActionCommand(
                    action="click",
                    x=500,
                    y=500,
                    target_description=f"Step for {user_command}",
                    reasoning="Single scripted step",
                )
            ],
        )

    def validate_action(self, before, after, user_command, action, *, step_number=1, total_steps=1) -> ValidationResult:
        desc = action.target_description or ""
        self.executed_steps.append((user_command, desc))
        idx = self._goal_step_index.get(user_command, 0) + 1
        self._goal_step_index[user_command] = idx
        if self._on_execute_step is not None:
            self._on_execute_step(user_command, idx)
        return ValidationResult(success=True, reason=f"Completed {desc}")

    def check_goal_complete(self, screenshot, user_command, completed_steps) -> GoalCheckResult:
        return GoalCheckResult(complete=True, reason="Done")

    def plan_interrupt(
        self,
        screenshot,
        interrupt_command,
        *,
        active_track,
        active_completed_steps,
        stack_frames,
        pending_tracks,
        completed_tracks,
    ) -> InterruptDecision:
        self.interrupt_calls.append(interrupt_command)
        assert self._interrupt_router is not None
        return self._interrupt_router(interrupt_command, active_track, pending_tracks, completed_tracks)


def test_pending_task_updated_in_place_before_starting() -> None:
    """If the target task has NOT started yet, rewrite its goal so the old song never plays."""
    iq: queue.Queue[str] = queue.Queue()
    ie = threading.Event()
    spoken: list[str] = []

    tracks = [
        TaskTrack(track_id="track_1", name="Photos", goal="Open Photos", reasoning="first"),
        TaskTrack(track_id="track_2", name="Music", goal="Play Song A", reasoning="second"),
    ]

    def on_step(goal: str, step_num: int) -> None:
        if goal == "Open Photos" and step_num == 1:
            iq.put("Play Song B instead of Song A")
            ie.set()

    def router(cmd, active, pending, completed) -> InterruptDecision:
        return InterruptDecision(
            reply_text="Got it, I'll play Song B when we get to Music.",
            updated_tracks=[TrackGoalUpdate(track_id="track_2", new_goal="Play Song B")],
            resume_current=True,
        )

    brain = _ScriptedInterruptBrain(tracks, on_execute_step=on_step, interrupt_router=router)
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

    summary = runner.run("Open Photos and play Song A")
    assert summary.success is True
    assert "Play Song A" not in brain.planned_goals
    assert "Play Song B" in brain.planned_goals
    assert spoken == ["Got it, I'll play Song B when we get to Music."]


def test_preempt_active_task_for_background_music_and_resume_with_completed_steps() -> None:
    """Modifying already-started Music mid-Photos preempts Photos, updates Music, and resumes Photos without repeating step 1."""
    iq: queue.Queue[str] = queue.Queue()
    ie = threading.Event()
    subtitles: list[tuple[str, str]] = []

    tracks = [
        TaskTrack(track_id="track_1", name="Music", goal="Play Song A", reasoning="music"),
        TaskTrack(track_id="track_2", name="Photos", goal="Browse Photos", reasoning="photos"),
    ]
    photos_steps = [
        ActionCommand(action="click", x=100, y=100, target_description="Photos Step 1", reasoning="open"),
        ActionCommand(action="click", x=200, y=200, target_description="Photos Step 2", reasoning="select"),
    ]

    def on_step(goal: str, step_num: int) -> None:
        if goal == "Browse Photos" and step_num == 1:
            iq.put("Switch the background music to Song B")
            ie.set()

    def router(cmd, active, pending, completed) -> InterruptDecision:
        assert any(t.name == "Music" for t in completed)
        assert active.name == "Photos"
        return InterruptDecision(
            reply_text="Switching Music to Song B, then returning to Photos.",
            preempt_tasks=[TaskTrack(track_id="mod_music", name="Switch Music", goal="Switch Music to Song B", reasoning="mod")],
            resume_current=True,
        )

    brain = _ScriptedInterruptBrain(
        tracks,
        on_execute_step=on_step,
        interrupt_router=router,
        multi_step_goals={"Browse Photos": photos_steps},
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
        interrupt_queue=iq,
        interrupt_event=ie,
        subtitle_fn=lambda spk, txt: subtitles.append((spk, txt)),
    )

    summary = runner.run("Play Song A then browse Photos")
    assert summary.success is True
    order = [desc for _, desc in brain.executed_steps]
    assert order == [
        "Step for Play Song A",
        "Photos Step 1",
        "Step for Switch Music to Song B",
        "Photos Step 2",
    ]
    assert any(spk == "INTERRUPT" for spk, _ in subtitles)
    # Resumed Photos track should preserve both attempt 1 (before interrupt) and attempt 2 (after resume)
    photos_summaries = [t for t in summary.tracks if t.name == "Photos"]
    assert len(photos_summaries) == 1
    assert len(photos_summaries[0].attempts) == 2


def test_compound_multi_modification_interrupt_preserves_order() -> None:
    """A single interrupt with two modifications runs them in order before resuming the original task."""
    iq: queue.Queue[str] = queue.Queue()
    ie = threading.Event()

    tracks = [TaskTrack(track_id="track_1", name="Mail", goal="Write Email", reasoning="orig")]
    mail_steps = [
        ActionCommand(action="click", x=100, y=100, target_description="Mail Step 1", reasoning="compose"),
        ActionCommand(action="click", x=200, y=200, target_description="Mail Step 2", reasoning="send"),
    ]

    def on_step(goal: str, step_num: int) -> None:
        if goal == "Write Email" and step_num == 1:
            iq.put("Change music and mute notifications")
            ie.set()

    def router(cmd, active, pending, completed) -> InterruptDecision:
        return InterruptDecision(
            reply_text="Switching music and muting notifications, then back to Mail.",
            preempt_tasks=[
                TaskTrack(track_id="m1", name="Music", goal="Change Music", reasoning="first mod"),
                TaskTrack(track_id="m2", name="Notifications", goal="Mute Notifications", reasoning="second mod"),
            ],
            resume_current=True,
        )

    brain = _ScriptedInterruptBrain(
        tracks,
        on_execute_step=on_step,
        interrupt_router=router,
        multi_step_goals={"Write Email": mail_steps},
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
        interrupt_queue=iq,
        interrupt_event=ie,
    )

    summary = runner.run("Write Email")
    assert summary.success is True
    assert [d for _, d in brain.executed_steps] == [
        "Mail Step 1",
        "Step for Change Music",
        "Step for Mute Notifications",
        "Mail Step 2",
    ]


def test_recursive_nested_interrupts_unwind_in_lifo_order() -> None:
    """depth 0 -> interrupted by depth 1 -> interrupted by depth 2 -> finishes 2 -> resumes 1 -> resumes 0."""
    iq: queue.Queue[str] = queue.Queue()
    ie = threading.Event()

    tracks = [TaskTrack(track_id="track_1", name="Task0", goal="Goal 0", reasoning="d0")]
    multi = {
        "Goal 0": [
            ActionCommand(action="click", x=100, y=100, target_description="D0-S1", reasoning="1"),
            ActionCommand(action="click", x=100, y=200, target_description="D0-S2", reasoning="2"),
        ],
        "Goal 1": [
            ActionCommand(action="click", x=200, y=100, target_description="D1-S1", reasoning="1"),
            ActionCommand(action="click", x=200, y=200, target_description="D1-S2", reasoning="2"),
        ],
        "Goal 2": [
            ActionCommand(action="click", x=300, y=100, target_description="D2-S1", reasoning="1"),
        ],
    }

    def on_step(goal: str, step_num: int) -> None:
        if goal == "Goal 0" and step_num == 1:
            iq.put("Do Goal 1 now")
            ie.set()
        elif goal == "Goal 1" and step_num == 1:
            iq.put("Wait do Goal 2 first")
            ie.set()

    def router(cmd, active, pending, completed) -> InterruptDecision:
        if "Goal 1" in cmd:
            return InterruptDecision(
                reply_text="Handling Goal 1, then returning to Goal 0.",
                preempt_tasks=[TaskTrack(track_id="g1", name="Task1", goal="Goal 1", reasoning="d1")],
                resume_current=True,
            )
        return InterruptDecision(
            reply_text="Handling Goal 2, then returning to Goal 1.",
            preempt_tasks=[TaskTrack(track_id="g2", name="Task2", goal="Goal 2", reasoning="d2")],
            resume_current=True,
        )

    brain = _ScriptedInterruptBrain(
        tracks,
        on_execute_step=on_step,
        interrupt_router=router,
        multi_step_goals=multi,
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
        interrupt_queue=iq,
        interrupt_event=ie,
    )

    summary = runner.run("Goal 0")
    assert summary.success is True
    assert [d for _, d in brain.executed_steps] == ["D0-S1", "D1-S1", "D2-S1", "D1-S2", "D0-S2"]
    assert len(brain.interrupt_calls) == 2


def test_always_on_listener_wake_interrupt_echo_guard_and_quit() -> None:
    """Verify idle wake, standalone 'Hey Aura' TTS reply, mid-task interrupt routing, echo guard, and 'Quit Aura'."""
    subtitles: list[tuple[str, str]] = []
    spoken: list[str] = []

    class _FakeSpeaker(SpeechOutput):
        def speak(self, text: str, *, blocking: bool = True) -> None:
            spoken.append(text)
            subtitles.append(("AURA", text))

    utterances = iter([
        (b"Hey Aura", "audio/wav"),
        (b"Hey Aura, play Jazz instead", "audio/wav"),
        (b"Quit Aura", "audio/wav"),
    ])
    followups = iter([
        (b"Open Notes", "audio/wav"),
    ])

    brain = _ScriptedInterruptBrain([])
    speaker = _FakeSpeaker(enabled=False, subtitle_fn=lambda s, t: subtitles.append((s, t)))
    listener = AlwaysOnVoiceListener(
        _cfg(),
        brain,
        speaker=speaker,
        subtitle_fn=lambda s, t: subtitles.append((s, t)),
        record_utterance_fn=lambda: next(utterances, None),
        record_followup_fn=lambda: next(followups, None),
    )

    # 1. Echo guard skips microphone while Aura is speaking
    listener.speaking_event.set()
    assert listener.process_once() is False
    listener.speaking_event.clear()

    # 2. Standalone "Hey Aura" when idle responds aloud + captures follow-up into command_queue
    assert listener.process_once() is True
    assert spoken[-1] == "Yes, I'm listening!"
    assert listener.command_queue.get_nowait() == "Open Notes"

    # 3. Mid-execution "Hey Aura, ..." routes to interrupt_queue and sets interrupt_event
    listener.executing_event.set()
    assert listener.process_once() is True
    assert listener.interrupt_event.is_set()
    assert listener.interrupt_queue.get_nowait() == "play Jazz instead"

    # 4. "Quit Aura" sets quit_event and interrupt_event
    assert listener.process_once() is True
    assert listener.quit_event.is_set()


def test_build_spoken_summary_and_subtitle_disabled_noop() -> None:
    summary = RunSummary(
        transcript="Open Music and Photos",
        success=True,
        tracks=[
            TrackSummary(track_id="t1", name="Music", goal="Open Music", success=True, final_message="ok"),
            TrackSummary(track_id="t2", name="Photos", goal="Open Photos", success=True, final_message="ok"),
        ],
        final_message="All done",
    )
    msg = build_spoken_summary(summary)
    assert "Music and Photos" in msg
    assert "anything else" in msg.lower()

    overlay = SubtitleOverlay(enabled=False)
    overlay.start()
    overlay.show("AURA", "Hello world")
    overlay.hide_temporarily()
    overlay.restore()
    overlay.clear()
    overlay.close()


def test_run_continuous_session_speaks_completion_summary_and_exits_on_quit() -> None:
    spoken: list[str] = []
    subtitles: list[tuple[str, str]] = []

    class _FakeSpeaker(SpeechOutput):
        def speak(self, text: str, *, blocking: bool = True) -> None:
            spoken.append(text)
            subtitles.append(("AURA", text))

    brain = _ScriptedInterruptBrain(
        [TaskTrack(track_id="track_1", name="Music", goal="Open Music", reasoning="test")]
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
    )
    speaker = _FakeSpeaker(enabled=False)
    listener = AlwaysOnVoiceListener(
        _cfg(),
        brain,
        speaker=speaker,
        record_utterance_fn=lambda: None,
        record_followup_fn=lambda: None,
    )
    listener.command_queue.put("Open Music")
    listener.command_queue.put("Quit Aura")

    rc = run_continuous_session(
        _cfg(),
        brain,
        runner,
        listener=listener,
        speaker=speaker,
        initial_command="Open Music",
    )
    assert rc == 0
    assert any("Music" in s and "anything else" in s.lower() for s in spoken)
    assert any("Goodbye" in s for s in spoken)
