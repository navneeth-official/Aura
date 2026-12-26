"""Context analyzer & parallel track executor for Aura."""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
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


class ParallelExecutor:
    """Decomposes a voice query into ordered task tracks and executes them.

    In the default ``sequential`` mode:
    - Completes ONE task/app 100% before starting the next (zero mixing/interleaving).
    - Expands only the active task's app window to fill the usable screen during that task.
    - Minimizes/hides the app window once its task finishes so no two windows compete.
    - Stops immediately without skipping ahead if a task cannot complete.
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
        on_event: EventCallback | None = None,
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
        self.on_event = on_event

    def _emit_event(self, event: AuraUIEvent) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            pass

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
    ) -> TrackSummary:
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
            step_callback=step_callback,
        )
        summary = agent.run(track.goal)
        return TrackSummary(
            track_id=track.track_id,
            name=track.name,
            goal=track.goal,
            success=summary.success,
            completed_steps=summary.completed_steps,
            attempts=summary.attempts,
            final_message=summary.final_message,
            run_dir=summary.run_dir,
        )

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
        touched_apps: list[str] = []
        seen_apps: set[str] = set()
        failed_at: TrackSummary | None = None
        cancelled = False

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

        for idx, track in enumerate(tracks, start=1):
            if self.cancel_event is not None and self.cancel_event.is_set():
                cancelled = True
                ordered_tracks.append(
                    TrackSummary(
                        track_id=track.track_id,
                        name=track.name,
                        goal=track.goal,
                        success=False,
                        final_message="Stopped by user.",
                    )
                )
                continue

            if failed_at is not None:
                ordered_tracks.append(
                    TrackSummary(
                        track_id=track.track_id,
                        name=track.name,
                        goal=track.goal,
                        success=False,
                        final_message=(
                            f"Not started because previous task {failed_at.track_id} ({failed_at.name}) "
                            "did not complete."
                        ),
                    )
                )
                continue

            progress[idx - 1] = TrackProgressItem(track_id=track.track_id, name=track.name, status="active")
            self._emit_event(
                AuraUIEvent(
                    status="working",
                    headline=f"Task {idx}/{total} · {track.name}",
                    detail=track.goal[:96],
                    transcript=command,
                    tracks=list(progress),
                    log_line=f"Starting task {idx}/{total}: {track.name}",
                )
            )

            print(f"\n[sequential] === Task {idx}/{total}: {track.track_id} ({track.name}) ===")
            print(f"[sequential] Goal: {track.goal}")

            def _on_step(step_text: str, _idx: int = idx, _name: str = track.name) -> None:
                self._emit_event(
                    AuraUIEvent(
                        status="working",
                        headline=f"Task {_idx}/{total} · {_name}",
                        detail=step_text[:96],
                        transcript=command,
                        tracks=list(progress),
                        log_line=f"[{_name}] {step_text}",
                    )
                )

            prefix = f"[task {idx}/{total} | {track.name}]" if total > 1 else ""
            res = self._run_track(
                track,
                run_dir,
                input_lock=None,
                screen_state=None,
                assigned_zone=None,
                window_fn=self.maximize_window_fn,
                label_prefix=prefix,
                use_track_subdir=total > 1,
                step_callback=_on_step,
            )
            ordered_tracks.append(res)
            all_completed.extend(res.completed_steps)
            all_attempts.extend(res.attempts)

            print(
                f"[sequential] Finished task {idx}/{total}: {res.track_id} ({res.name}) "
                f"success={res.success}: {res.final_message}"
            )

            progress[idx - 1] = TrackProgressItem(
                track_id=track.track_id,
                name=track.name,
                status="done" if res.success else "failed",
            )
            self._emit_event(
                AuraUIEvent(
                    status="working" if res.success else "stopped" if (self.cancel_event and self.cancel_event.is_set()) else "error",
                    headline=f"Task {idx}/{total} · {track.name}",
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

            if not res.success:
                failed_at = res
                print(
                    f"[sequential] Stopping before remaining tasks because {res.track_id} ({res.name}) "
                    "did not complete."
                )

        all_ok = (not cancelled) and all(ts.success for ts in ordered_tracks)
        succeeded_count = sum(1 for ts in ordered_tracks if ts.success)

        # After ALL tasks complete, restore every task window and tile them for one-glance confirmation
        if all_ok and total > 0:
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
            self.restore_and_tile_fn(touched_apps, "final overview of all completed tasks")

        if cancelled:
            final_message = f"Stopped by user after {succeeded_count}/{total} task(s)."
        elif all_ok:
            final_message = (
                f"Successfully completed all {total}/{total} sequential task(s) "
                f"({len(all_completed)} total subtask(s))."
            )
        else:
            final_message = (
                f"Incomplete — {succeeded_count}/{total} task(s) completed sequentially. "
                + (
                    f"Stopped at {failed_at.track_id} ({failed_at.name}): {failed_at.final_message}"
                    if failed_at is not None
                    else ""
                )
            )

        summary = RunSummary(
            transcript=command,
            success=all_ok,
            completed_steps=all_completed,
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
            track_summary = self._run_track(tracks[0], run_dir, None, None)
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
                    fut = pool.submit(
                        self._run_track,
                        track,
                        run_dir,
                        input_lock,
                        screen_state,
                        assigned_zone=zone_by_track.get(tid),
                        label_prefix=f"[{track.track_id} | {track.name}]",
                        use_track_subdir=True,
                    )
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
                followup_summary = self._run_track(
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
