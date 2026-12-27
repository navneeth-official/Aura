"""Context analyzer & parallel track executor for Aura."""

from __future__ import annotations

import inspect
import queue
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from aura.agent import AuraAgent, ScreenState
from aura.config import AuraConfig
from aura.events import AuraUIEvent, EventCallback, TrackProgressItem
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain
from aura.schemas import (
    ActionCommand,
    AttemptRecord,
    NormalizedBox,
    RunSummary,
    TaskTrack,
    TrackSummary,
)
from aura.screen import Screenshot, capture_screenshot
from aura.window_manager import (
    arrange_windows_visible,
    compute_normalized_zones,
    maximize_frontmost_window,
    minimize_all_windows,
    restore_and_tile_windows,
)


@dataclass
class _TaskFrame:
    """Single activation frame on Aura's explicit recursive task call stack."""

    track: TaskTrack
    completed_steps: list[ActionCommand] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)
    depth: int = 0
    is_interrupt: bool = False
    parent_track_id: str | None = None


class ParallelExecutor:
    """Decomposes a voice query into ordered task tracks and executes them.

    In the default ``sequential`` mode:
    - Thinks before executing to check feasibility, token-efficiency, and ambiguities (asking the user if needed).
    - Completes ONE task/app 100% before starting the next (zero mixing/interleaving).
    - Supports recursive mid-execution interrupts & immediate stop/report requests via an explicit LIFO
      call stack: modifies pending tasks in place so old goals never run, OR preempts the active task to run
      urgent modification(s) immediately (even nested interrupts inside interrupts!) before popping back.
    - Expands only the active task's app window to fill the usable screen during that task.
    - Minimizes/hides the app window once its task finishes so no two windows compete.
    - After ALL tasks finish, restores/un-minimizes every task app and tiles them side-by-side
      so the user can confirm every task at a glance without reopening each app.

    When ``config.execution_mode == 'parallel'``, runs independent tracks concurrently.
    """

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain,
        executor: ActionExecutor | None = None,
        screenshot_fn: Callable[[], Screenshot] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        window_layout_fn: Callable[[str], int] | None = None,
        maximize_window_fn: Callable[[str], int] | None = None,
        minimize_windows_fn: Callable[[str], list[str]] | None = None,
        restore_and_tile_fn: Callable[[list[str], str], int] | None = None,
        cancel_event: threading.Event | None = None,
        interrupt_queue: queue.Queue[str] | None = None,
        interrupt_event: threading.Event | None = None,
        on_event: EventCallback | None = None,
        subtitle_fn: Callable[[str, str], None] | None = None,
        speak_fn: Callable[[str], None] | None = None,
        ask_user_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self.config = config
        self.brain = brain
        self.executor = executor or ActionExecutor(
            dry_run=config.dry_run,
            move_duration=config.mouse_move_duration,
        )
        self.screenshot_fn = screenshot_fn or capture_screenshot
        self.sleep_fn = sleep_fn
        self.window_layout_fn = window_layout_fn or (
            lambda reason="": arrange_windows_visible(config, reason=reason)
        )
        self.maximize_window_fn = maximize_window_fn or (
            lambda reason="": maximize_frontmost_window(config, reason=reason)
        )
        self.minimize_windows_fn = minimize_windows_fn or (
            lambda reason="": minimize_all_windows(config, reason=reason)
        )
        self.restore_and_tile_fn = restore_and_tile_fn or (
            lambda apps, reason="": restore_and_tile_windows(config, apps or None, reason=reason)
        )
        self.cancel_event = cancel_event
        self.interrupt_queue = interrupt_queue
        self.interrupt_event = interrupt_event
        self.on_event = on_event
        self.subtitle_fn = subtitle_fn
        self.speak_fn = speak_fn
        self.ask_user_fn = ask_user_fn

    def _emit_event(self, event: AuraUIEvent) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            pass

    def _sub(self, speaker: str, text: str) -> None:
        if self.subtitle_fn is not None:
            try:
                self.subtitle_fn(speaker, text)
            except Exception:
                pass

    def _speak(self, text: str) -> None:
        if self.speak_fn is not None:
            try:
                self.speak_fn(text)
            except Exception:
                pass
        else:
            self._sub("AURA", text)

    def _create_run_dir(self) -> Path | None:
        if not self.config.save_artifacts:
            return None
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run_dir = self.config.runs_dir / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    @staticmethod
    def _save_text(run_dir: Path | None, filename: str, content: str) -> str | None:
        if run_dir is None:
            return None
        path = run_dir / filename
        path.write_text(content, encoding="utf-8")
        return str(path)

    def run_from_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> RunSummary:
        """Transcribe audio and execute the decomposed track sequence."""
        print("[i] Transcribing voice command...")
        transcript = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type)
        print(f"[i] Transcript: {transcript}")
        return self.run(transcript)

    def _drain_interrupts(self) -> list[str]:
        items: list[str] = []
        if self.interrupt_queue is not None:
            while True:
                try:
                    msg = self.interrupt_queue.get_nowait().strip()
                    if msg:
                        items.append(msg)
                except queue.Empty:
                    break
        if self.interrupt_event is not None:
            self.interrupt_event.clear()
        return items

    def _run_track(
        self,
        track: TaskTrack,
        run_dir: Path | None,
        input_lock: threading.Lock | None,
        screen_state: ScreenState | None,
        *,
        assigned_zone: NormalizedBox | None = None,
        window_fn: Callable[[str], int] | None = None,
        label_prefix: str = "",
        use_track_subdir: bool = False,
        step_callback: Callable[[str], None] | None = None,
        initial_completed_steps: list[ActionCommand] | None = None,
        use_interrupt: bool = False,
        observations: list[str] | None = None,
    ) -> tuple[TrackSummary, bool]:
        track_dir = (run_dir / "tracks" / track.track_id) if (run_dir is not None and use_track_subdir) else run_dir
        agent = AuraAgent(
            config=self.config,
            brain=self.brain,
            executor=self.executor,
            screenshot_fn=self.screenshot_fn,
            sleep_fn=self.sleep_fn,
            input_lock=input_lock,
            screen_state=screen_state,
            window_layout_fn=window_fn if window_fn is not None else self.window_layout_fn,
            assigned_zone=assigned_zone,
            log_prefix=label_prefix,
            run_dir_override=track_dir,
            cancel_event=self.cancel_event,
            interrupt_event=self.interrupt_event if use_interrupt else None,
            step_callback=step_callback,
            speak_fn=self.speak_fn,
            ask_user_fn=self.ask_user_fn,
            subtitle_fn=self.subtitle_fn,
            observations=observations,
        )
        summary = agent.run(
            track.goal,
            initial_completed_steps=initial_completed_steps,
        )
        track_summary = TrackSummary(
            track_id=track.track_id,
            name=track.name,
            goal=track.goal,
            success=summary.success,
            completed_steps=summary.completed_steps,
            attempts=summary.attempts,
            final_message=summary.final_message,
            run_dir=summary.run_dir,
        )
        return track_summary, summary.interrupted

    def _call_plan_interrupt(
        self,
        shot: Screenshot,
        utterance: str,
        *,
        active_track: TaskTrack,
        active_completed_steps: list[ActionCommand],
        stack_frames: list[TaskTrack],
        pending_tracks: list[TaskTrack],
        completed_tracks: list[TaskTrack],
        observations: list[str],
    ):  # type: ignore[no-untyped-def]
        kwargs: dict[str, object] = {
            "active_track": active_track,
            "active_completed_steps": active_completed_steps,
            "stack_frames": stack_frames,
            "pending_tracks": pending_tracks,
            "completed_tracks": completed_tracks,
        }
        try:
            sig = inspect.signature(self.brain.plan_interrupt)
            if "observations" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                kwargs["observations"] = list(observations)
        except (TypeError, ValueError):
            pass
        return self.brain.plan_interrupt(shot, utterance, **kwargs)  # type: ignore[arg-type]

    def _apply_interrupt_utterances(
        self,
        utterances: list[str],
        current_frame: _TaskFrame,
        stack: list[_TaskFrame],
        pending_original: list[TaskTrack],
        completed_tracks: list[TaskTrack],
        interrupt_counter: list[int],
        observations: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Route one or more queued modification/stop utterances onto the live LIFO task stack.

        Returns ``(stop_all, stop_message)``.
        """
        obs_list = observations if observations is not None else []
        working_current: _TaskFrame | None = current_frame
        for utterance in utterances:
            interrupt_counter[0] += 1
            int_num = interrupt_counter[0]
            self._sub("INTERRUPT", utterance)
            print(f"\n[interrupt #{int_num}] Routing mid-execution modification: {utterance}")

            active_track = working_current.track if working_current is not None else (
                stack[-1].track if stack else TaskTrack(
                    track_id="idle", name="Current", goal="None", reasoning="No active frame"
                )
            )
            active_steps = working_current.completed_steps if working_current is not None else []
            suspended_tracks = [f.track for f in reversed(stack)]

            shot = self.screenshot_fn()
            decision = self._call_plan_interrupt(
                shot,
                utterance,
                active_track=active_track,
                active_completed_steps=active_steps,
                stack_frames=suspended_tracks,
                pending_tracks=list(pending_original),
                completed_tracks=list(completed_tracks),
                observations=obs_list,
            )

            if getattr(decision, "stop_all", False):
                msg = (decision.spoken_answer or decision.reply_text or "Stopped by user.").strip()
                print(f"[interrupt #{int_num}] STOP ALL: {msg}")
                self._speak(msg)
                stack.clear()
                pending_original.clear()
                return True, msg

            print(f"[interrupt #{int_num}] {decision.reply_text}")
            self._speak(decision.reply_text)

            # 1. Drop cancelled pending/suspended/active tracks
            if decision.cancelled_track_ids:
                cancelled_set = set(decision.cancelled_track_ids)
                pending_original[:] = [t for t in pending_original if t.track_id not in cancelled_set]
                stack[:] = [f for f in stack if f.track.track_id not in cancelled_set]
                if working_current is not None and working_current.track.track_id in cancelled_set:
                    working_current = None
                print(f"[interrupt #{int_num}] Cancelled task(s): {', '.join(decision.cancelled_track_ids)}")

            # 2. Rewrite pending / suspended / active tracks in place so old goals never execute
            for upd in decision.updated_tracks:
                updated = False
                for i, pending in enumerate(pending_original):
                    if pending.track_id == upd.track_id:
                        pending_original[i] = TaskTrack(
                            track_id=pending.track_id,
                            name=pending.name,
                            goal=upd.new_goal,
                            depends_on=pending.depends_on,
                            reasoning=upd.reasoning or pending.reasoning,
                        )
                        print(f"[interrupt #{int_num}] Updated pending {pending.track_id} ({pending.name}) -> {upd.new_goal}")
                        updated = True
                        break
                if updated:
                    continue
                if working_current is not None and working_current.track.track_id == upd.track_id:
                    working_current.track = TaskTrack(
                        track_id=working_current.track.track_id,
                        name=working_current.track.name,
                        goal=upd.new_goal,
                        depends_on=working_current.track.depends_on,
                        reasoning=upd.reasoning or working_current.track.reasoning,
                    )
                    print(f"[interrupt #{int_num}] Updated active {working_current.track.track_id} ({working_current.track.name}) -> {upd.new_goal}")
                    continue
                for sf in stack:
                    if sf.track.track_id == upd.track_id:
                        sf.track = TaskTrack(
                            track_id=sf.track.track_id,
                            name=sf.track.name,
                            goal=upd.new_goal,
                            depends_on=sf.track.depends_on,
                            reasoning=upd.reasoning or sf.track.reasoning,
                        )
                        print(f"[interrupt #{int_num}] Updated suspended {sf.track.track_id} ({sf.track.name}) -> {upd.new_goal}")
                        break

            # 3. Suspend/resume or replace the currently active frame
            base_depth = working_current.depth if working_current is not None else 0
            parent_id = working_current.track.track_id if working_current is not None else None
            if working_current is not None:
                if decision.resume_current:
                    if decision.resume_goal_override:
                        working_current.track = TaskTrack(
                            track_id=working_current.track.track_id,
                            name=working_current.track.name,
                            goal=decision.resume_goal_override,
                            depends_on=working_current.track.depends_on,
                            reasoning=working_current.track.reasoning,
                        )
                    stack.append(working_current)
                    print(
                        f"[interrupt #{int_num}] Saved '{working_current.track.name}' on stack "
                        f"(depth {working_current.depth}, {len(working_current.completed_steps)} step(s) done) to resume after modification."
                    )
                else:
                    print(f"[interrupt #{int_num}] Replacing active task '{working_current.track.name}'.")
                working_current = None

            # 4. Push urgent/preempt tasks in reverse order so preempt_tasks[0] runs FIRST
            if decision.preempt_tasks:
                for sub_idx, ptask in reversed(list(enumerate(decision.preempt_tasks, start=1))):
                    new_id = f"int_{int_num}_{sub_idx}"
                    stack.append(
                        _TaskFrame(
                            track=TaskTrack(
                                track_id=new_id,
                                name=ptask.name,
                                goal=ptask.goal,
                                depends_on=[],
                                reasoning=ptask.reasoning or f"Mid-execution interrupt #{int_num}",
                            ),
                            depth=base_depth + 1,
                            is_interrupt=True,
                            parent_track_id=parent_id,
                        )
                    )
                names = ", ".join(t.name for t in decision.preempt_tasks)
                print(
                    f"[interrupt #{int_num}] Pushed {len(decision.preempt_tasks)} urgent task(s) "
                    f"at stack depth {base_depth + 1}: {names}"
                )
        return False, ""

    def _run_sequential(
        self,
        command: str,
        tracks: list[TaskTrack],
        run_dir: Path | None,
        decomposition_path: str | None,
    ) -> RunSummary:
        total = len(tracks)
        print(f"[sequential] Planned {total} sequential task(s) (one app/window at a time):")
        for idx, track in enumerate(tracks, start=1):
            print(f"  {idx}. {track.track_id}: {track.name} -> {track.goal}")

        ordered_tracks: list[TrackSummary] = []
        all_completed: list[ActionCommand] = []
        all_attempts: list[AttemptRecord] = []
        observations: list[str] = []
        completed_track_objs: list[TaskTrack] = []
        touched_apps: list[str] = []
        seen_apps: set[str] = set()
        failed_at: TrackSummary | None = None
        cancelled = False
        stop_message = ""
        interrupt_counter = [0]

        pending_original: list[TaskTrack] = list(tracks)
        stack: list[_TaskFrame] = []
        orig_index_by_id = {t.track_id: i for i, t in enumerate(tracks)}

        progress: list[TrackProgressItem] = [
            TrackProgressItem(track_id=t.track_id, name=t.name, status="pending")
            for t in tracks
        ]
        self._emit_event(
            AuraUIEvent(
                status="working",
                headline=f"Running 0/{total} task(s)",
                detail=f"Starting {tracks[0].name}..." if tracks else "",
                transcript=command,
                tracks=list(progress),
            )
        )
        if tracks:
            self._sub("TASK", f"1/{total} · {tracks[0].name}: {tracks[0].goal[:80]}")

        while stack or pending_original:
            if self.cancel_event is not None and self.cancel_event.is_set():
                cancelled = True
                remaining_tracks = [f.track for f in reversed(stack)] + pending_original
                for rem in remaining_tracks:
                    ordered_tracks.append(
                        TrackSummary(
                            track_id=rem.track_id,
                            name=rem.name,
                            goal=rem.goal,
                            success=False,
                            final_message="Stopped by user.",
                        )
                    )
                break

            if failed_at is not None:
                remaining_tracks = [f.track for f in reversed(stack)] + pending_original
                for rem in remaining_tracks:
                    ordered_tracks.append(
                        TrackSummary(
                            track_id=rem.track_id,
                            name=rem.name,
                            goal=rem.goal,
                            success=False,
                            final_message=(
                                f"Not started because previous task {failed_at.track_id} ({failed_at.name}) "
                                "did not complete."
                            ),
                        )
                    )
                break

            if not stack:
                next_orig = pending_original.pop(0)
                stack.append(_TaskFrame(track=next_orig, depth=0, is_interrupt=False))

            frame = stack.pop()

            # Check if a mid-execution interrupt arrived right BEFORE starting this frame
            # (allows modifying an unstarted task before it even opens!)
            pre_interrupts = self._drain_interrupts()
            if pre_interrupts:
                should_stop, stop_msg = self._apply_interrupt_utterances(
                    pre_interrupts,
                    frame,
                    stack,
                    pending_original,
                    completed_track_objs,
                    interrupt_counter,
                    observations=observations,
                )
                if should_stop:
                    cancelled = True
                    stop_message = stop_msg
                    break
                continue

            track = frame.track
            orig_idx = orig_index_by_id.get(track.track_id)
            if orig_idx is not None:
                progress[orig_idx] = TrackProgressItem(track_id=track.track_id, name=track.name, status="active")

            depth_tag = f" [depth {frame.depth}]" if frame.depth > 0 else ""
            resumed_tag = f" (resuming, {len(frame.completed_steps)} step(s) done)" if frame.completed_steps else ""
            headline = (
                f"Interrupt{depth_tag} · {track.name}"
                if frame.is_interrupt
                else f"Task {(orig_idx + 1) if orig_idx is not None else '?'}/{total} · {track.name}"
            )
            self._emit_event(
                AuraUIEvent(
                    status="working",
                    headline=headline,
                    detail=track.goal[:96],
                    transcript=command,
                    tracks=list(progress),
                    log_line=f"Starting {headline}{resumed_tag}",
                )
            )
            self._sub("INTERRUPT" if frame.is_interrupt else "TASK", f"{headline}: {track.goal[:90]}")

            print(f"\n[sequential] === {headline}{resumed_tag} ===")
            print(f"[sequential] Goal: {track.goal}")

            def _on_step(step_text: str, _hl: str = headline, _name: str = track.name) -> None:
                self._emit_event(
                    AuraUIEvent(
                        status="working",
                        headline=_hl,
                        detail=step_text[:96],
                        transcript=command,
                        tracks=list(progress),
                        log_line=f"[{_name}] {step_text}",
                    )
                )
                self._sub("TASK", f"{_name} · {step_text[:90]}")

            prefix = (
                f"[int depth={frame.depth} | {track.name}]"
                if frame.is_interrupt
                else (f"[task {(orig_idx or 0) + 1}/{total} | {track.name}]" if total > 1 else "")
            )
            res, was_interrupted = self._run_track(
                track,
                run_dir,
                input_lock=None,
                screen_state=None,
                assigned_zone=None,
                window_fn=self.maximize_window_fn,
                label_prefix=prefix,
                use_track_subdir=total > 1 or frame.is_interrupt,
                step_callback=_on_step,
                initial_completed_steps=frame.completed_steps or None,
                use_interrupt=True,
                observations=observations,
            )

            if was_interrupted:
                frame.completed_steps = list(res.completed_steps)
                frame.attempts.extend(res.attempts)
                # Minimize the current app briefly before switching to an urgent modification
                minimized = self.minimize_windows_fn(f"paused {track.track_id} ({track.name})")
                for app_name in minimized:
                    if app_name not in seen_apps:
                        seen_apps.add(app_name)
                        touched_apps.append(app_name)

                mid_interrupts = self._drain_interrupts()
                if mid_interrupts:
                    should_stop, stop_msg = self._apply_interrupt_utterances(
                        mid_interrupts,
                        frame,
                        stack,
                        pending_original,
                        completed_track_objs,
                        interrupt_counter,
                        observations=observations,
                    )
                    if should_stop:
                        cancelled = True
                        stop_message = stop_msg
                        all_completed.extend(frame.completed_steps)
                        all_attempts.extend(frame.attempts)
                        break
                else:
                    # Spurious interrupt signal with empty queue -> resume cleanly
                    stack.append(frame)
                continue

            if frame.attempts:
                merged_attempts = frame.attempts + res.attempts
                res = res.model_copy(update={"attempts": merged_attempts})
            ordered_tracks.append(res)
            all_completed.extend(res.completed_steps)
            all_attempts.extend(res.attempts)

            print(
                f"[sequential] Finished {headline}: {res.track_id} ({res.name}) "
                f"success={res.success}: {res.final_message}"
            )

            if orig_idx is not None:
                progress[orig_idx] = TrackProgressItem(
                    track_id=track.track_id,
                    name=track.name,
                    status="done" if res.success else "failed",
                )
            self._emit_event(
                AuraUIEvent(
                    status="working" if res.success else "stopped" if (self.cancel_event and self.cancel_event.is_set()) else "error",
                    headline=headline,
                    detail=res.final_message[:96],
                    transcript=command,
                    tracks=list(progress),
                    log_line=f"Finished {track.name}: {'OK' if res.success else res.final_message}",
                )
            )

            if self.cancel_event is not None and self.cancel_event.is_set():
                cancelled = True
                continue

            # Minimize/hide this task's app window(s) before opening the next app
            # (or before restoring all windows together at the end).
            minimized = self.minimize_windows_fn(f"after {res.track_id} ({res.name})")
            for app_name in minimized:
                if app_name not in seen_apps:
                    seen_apps.add(app_name)
                    touched_apps.append(app_name)

            if res.success:
                completed_track_objs.append(track)
            else:
                failed_at = res
                print(
                    f"[sequential] Stopping before remaining tasks because {res.track_id} ({res.name}) "
                    "did not complete."
                )

        all_ok = (not cancelled) and all(ts.success for ts in ordered_tracks)
        succeeded_count = sum(1 for ts in ordered_tracks if ts.success)
        final_total = len(ordered_tracks) or total

        # After ALL tasks complete, restore every task window and tile them for one-glance confirmation
        if all_ok and final_total > 0:
            print("\n[window] All tasks completed! Restoring and arranging all windows for final review...")
            self._emit_event(
                AuraUIEvent(
                    status="working",
                    headline="Arranging windows...",
                    detail="Restoring all completed task windows side-by-side",
                    transcript=command,
                    tracks=list(progress),
                )
            )
            self._sub("TASK", "Arranging all completed windows side-by-side...")
            self.restore_and_tile_fn(touched_apps, "final overview of all completed tasks")

        if cancelled:
            final_message = stop_message or f"Stopped by user after {succeeded_count}/{final_total} task(s)."
        elif all_ok:
            final_message = (
                f"Successfully completed all {final_total}/{final_total} sequential task(s) "
                f"({len(all_completed)} total subtask(s))."
            )
        else:
            final_message = (
                f"Incomplete — {succeeded_count}/{final_total} task(s) completed sequentially. "
                + (
                    f"Stopped at {failed_at.track_id} ({failed_at.name}): {failed_at.final_message}"
                    if failed_at is not None
                    else ""
                )
            )

        reflection_note: str | None = None
        reflect_fn = getattr(self.brain, "reflect_after_execution", None)
        if (
            self.config.enable_thinking
            and reflect_fn is not None
            and (not all_ok or len(all_attempts) >= 4 or observations)
        ):
            try:
                refl = reflect_fn(
                    command,
                    success=all_ok,
                    track_count=final_total,
                    total_steps=len(all_completed),
                    total_attempts=len(all_attempts),
                    observations=observations,
                )
                note = (getattr(refl, "summary_note", "") or "").strip()
                if note:
                    reflection_note = note
                    print(f"[think] Future tip: {note}")
            except Exception as exc:
                print(f"[think] Reflection skipped ({type(exc).__name__}: {exc})")

        summary = RunSummary(
            transcript=command,
            success=all_ok,
            interrupted=cancelled,
            completed_steps=all_completed,
            observations=observations,
            reflection=reflection_note,
            attempts=all_attempts,
            tracks=ordered_tracks,
            decomposition_file=decomposition_path,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary

    def run(self, command: str) -> RunSummary:
        """Analyze command into tasks and execute sequentially (default) or concurrently."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        if self.config.execution_mode == "sequential":
            # Start with a clean desktop (Dock visible, no competing open windows)
            self.minimize_windows_fn("initial clean desktop")
        elif self.window_layout_fn is not None:
            self.window_layout_fn("initial desktop setup")

        initial_shot = self.screenshot_fn()

        # Pre-execution strategic thinking: check feasibility, token efficiency, ambiguities, & suggestions
        think_fn = getattr(self.brain, "think_before_execution", None)
        if self.config.execution_mode == "sequential" and self.config.enable_thinking and think_fn is not None:
            print("[think] Evaluating scope, feasibility, and lowest-token strategy...")
            thought = think_fn(initial_shot, command)
            print(f"[think] Feasible={thought.feasible} action={thought.action} | {thought.strategy_summary}")
            self._save_text(run_dir, "pre_thought.json", thought.model_dump_json(indent=2) + "\n")

            if thought.action == "stop_and_report":
                msg = (thought.spoken_message or thought.strategy_summary).strip()
                self._speak(msg)
                summary = RunSummary(
                    transcript=command,
                    success=False,
                    final_message=msg,
                    run_dir=str(run_dir) if run_dir is not None else None,
                )
                self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
                return summary

            if thought.action == "ask_user":
                prompt_text = (thought.spoken_message or thought.question_for_user or "").strip()
                if self.ask_user_fn is not None and prompt_text:
                    answer = self.ask_user_fn(prompt_text)
                    if answer is None:
                        summary = RunSummary(
                            transcript=command,
                            success=False,
                            final_message=f"Waiting for clarification: {prompt_text}",
                            run_dir=str(run_dir) if run_dir is not None else None,
                        )
                        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
                        return summary
                    ans_lower = answer.lower()
                    if any(tok in ans_lower for tok in ("stop", "cancel", "abort", "never mind", "forget it", "no thanks")):
                        msg = "Okay, cancelled before starting."
                        self._speak(msg)
                        summary = RunSummary(
                            transcript=command,
                            success=False,
                            interrupted=True,
                            final_message=msg,
                            run_dir=str(run_dir) if run_dir is not None else None,
                        )
                        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
                        return summary
                    if any(tok in ans_lower for tok in ("yes", "sure", "okay", "ok", "go ahead", "sounds good", "please")) and thought.refined_goal:
                        command = thought.refined_goal
                    else:
                        command = f"{command}\nUser clarification/preference: {answer}"
                    print(f"[think] Updated command after user response -> {command}")
                elif prompt_text:
                    # Non-interactive mode (--text / --mock) with no ask_user_fn: report clearly instead of brute-forcing
                    self._speak(prompt_text)
                    if not thought.feasible:
                        summary = RunSummary(
                            transcript=command,
                            success=False,
                            final_message=prompt_text,
                            run_dir=str(run_dir) if run_dir is not None else None,
                        )
                        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
                        return summary
            elif thought.action in ("proceed", "switch_strategy"):
                if thought.spoken_message:
                    self._speak(thought.spoken_message)
                if thought.refined_goal:
                    command = thought.refined_goal

        print(
            "[analyzer] Breaking command into ordered sequential task(s)..."
            if self.config.execution_mode == "sequential"
            else "[analyzer] Analyzing command for parallel execution tracks..."
        )
        decomposition = self.brain.analyze_and_decompose(initial_shot, command)
        decomposition_path = self._save_text(
            run_dir,
            "decomposition.json",
            decomposition.model_dump_json(indent=2, exclude_none=True) + "\n",
        )

        tracks = decomposition.tracks
        if not tracks:
            tracks = [
                TaskTrack(
                    track_id="track_1",
                    name="Primary task",
                    goal=command,
                    depends_on=[],
                    reasoning="Fallback single track.",
                )
            ]

        if self.config.execution_mode == "sequential":
            return self._run_sequential(command, tracks, run_dir, decomposition_path)

        is_parallel = len(tracks) > 1
        zones = (
            compute_normalized_zones(
                len(tracks),
                menu_bar_height=self.config.menu_bar_reserve_px,
                dock_height=self.config.dock_reserve_px,
                gap=self.config.window_gap_px,
            )
            if is_parallel
            else [None]
        )
        zone_by_track: dict[str, NormalizedBox | None] = {
            track.track_id: zone for track, zone in zip(tracks, zones)
        }

        print(f"[analyzer] Identified {len(tracks)} track(s):")
        for track in tracks:
            deps = f" (after {', '.join(track.depends_on)})" if track.depends_on else " (parallel)"
            zone = zone_by_track[track.track_id]
            zone_label = f" [zone {zone.describe()}]" if zone is not None else ""
            print(f"  - {track.track_id}: {track.name}{deps}{zone_label} -> {track.goal}")

        # Single-track fast path (AuraAgent already runs goal_check internally)
        if not is_parallel:
            track_summary, _ = self._run_track(tracks[0], run_dir, None, None)
            summary = RunSummary(
                transcript=command,
                success=track_summary.success,
                completed_steps=track_summary.completed_steps,
                attempts=track_summary.attempts,
                tracks=[track_summary],
                decomposition_file=decomposition_path,
                final_message=track_summary.final_message,
                run_dir=str(run_dir) if run_dir is not None else None,
            )
            self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
            return summary

        # Multi-track DAG scheduler with shared input_lock & screen_state staleness guard
        input_lock = threading.Lock()
        screen_state = ScreenState()
        track_ids = {t.track_id for t in tracks}
        pending: dict[str, TaskTrack] = {t.track_id: t for t in tracks}
        results: dict[str, TrackSummary] = {}
        running: dict[Future[TrackSummary], str] = {}

        def _run_parallel_summary(t: TaskTrack, zone: NormalizedBox | None) -> TrackSummary:
            ts, _ = self._run_track(
                t,
                run_dir,
                input_lock,
                screen_state,
                assigned_zone=zone,
                label_prefix=f"[{t.track_id} | {t.name}]",
                use_track_subdir=True,
            )
            return ts

        with ThreadPoolExecutor(max_workers=len(tracks)) as pool:
            while pending or running:
                ready_ids = [
                    tid
                    for tid, track in pending.items()
                    if all(dep not in track_ids or dep in results for dep in track.depends_on)
                ]

                if not ready_ids and not running:
                    ready_ids = [next(iter(pending))]

                for tid in ready_ids:
                    track = pending.pop(tid)
                    deps_failed = [
                        dep for dep in track.depends_on if dep in results and not results[dep].success
                    ]
                    if deps_failed:
                        results[tid] = TrackSummary(
                            track_id=track.track_id,
                            name=track.name,
                            goal=track.goal,
                            success=False,
                            final_message=f"Skipped because prerequisite track(s) failed: {', '.join(deps_failed)}",
                        )
                        continue
                    print(f"[parallel] Launching {track.track_id} ({track.name})...")
                    fut = pool.submit(_run_parallel_summary, track, zone_by_track.get(tid))
                    running[fut] = tid

                if running:
                    done, _ = wait(set(running.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        tid = running.pop(fut)
                        try:
                            res = fut.result()
                        except Exception as exc:
                            track = next(t for t in tracks if t.track_id == tid)
                            res = TrackSummary(
                                track_id=tid,
                                name=track.name,
                                goal=track.goal,
                                success=False,
                                final_message=f"Track error: {type(exc).__name__}: {exc}",
                            )
                        results[tid] = res
                        print(
                            f"[parallel] Finished {res.track_id} ({res.name}) "
                            f"success={res.success}: {res.final_message}"
                        )

        ordered_tracks = [results[t.track_id] for t in tracks]
        all_completed: list[ActionCommand] = []
        all_attempts: list[AttemptRecord] = []
        for ts in ordered_tracks:
            all_completed.extend(ts.completed_steps)
            all_attempts.extend(ts.attempts)

        all_tracks_ok = all(ts.success for ts in ordered_tracks)
        global_goal_check_path: str | None = None
        all_ok = all_tracks_ok

        # Final global audit: ONLY report Success=True if ALL clauses of the original user query are complete
        if all_tracks_ok:
            if self.window_layout_fn is not None:
                self.window_layout_fn("final global audit")
            final_shot = self.screenshot_fn()
            print("\n[audit] Running final global goal check against full user query...")
            global_check = self.brain.check_goal_complete(final_shot, command, all_completed)
            global_goal_check_path = self._save_text(
                run_dir,
                "global_goal_check.json",
                global_check.model_dump_json(indent=2) + "\n",
            )
            print(f"[audit] Global goal complete={global_check.complete}: {global_check.reason}")

            if not global_check.complete:
                followup_goal = global_check.remaining_work or global_check.reason
                print(f"[audit] Finishing remaining work: {followup_goal}")
                followup_track = TaskTrack(
                    track_id="track_followup",
                    name="Remaining work",
                    goal=followup_goal,
                    depends_on=[],
                    reasoning="Follow-up track spawned by final global goal audit.",
                )
                followup_summary, _ = self._run_track(
                    followup_track,
                    run_dir,
                    input_lock,
                    screen_state,
                    label_prefix="[track_followup | Remaining work]",
                    use_track_subdir=True,
                )
                ordered_tracks.append(followup_summary)
                all_completed.extend(followup_summary.completed_steps)
                all_attempts.extend(followup_summary.attempts)
                all_ok = followup_summary.success

        succeeded_count = sum(1 for ts in ordered_tracks if ts.success)
        if all_ok:
            final_message = (
                f"Successfully completed all {len(ordered_tracks)}/{len(ordered_tracks)} track(s) "
                f"({len(all_completed)} total subtask(s))."
            )
        else:
            failed_msgs = [
                f"{ts.track_id} ({ts.name}): {ts.final_message}"
                for ts in ordered_tracks
                if not ts.success
            ]
            final_message = (
                f"Incomplete — {succeeded_count}/{len(ordered_tracks)} track(s) succeeded. "
                + " | ".join(failed_msgs)
            )

        summary = RunSummary(
            transcript=command,
            success=all_ok,
            completed_steps=all_completed,
            attempts=all_attempts,
            tracks=ordered_tracks,
            decomposition_file=decomposition_path,
            global_goal_check_file=global_goal_check_path,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary


SequentialExecutor = ParallelExecutor
