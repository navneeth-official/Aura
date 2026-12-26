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
from aura.window_manager import arrange_windows_visible, compute_normalized_zones


class ParallelExecutor:
    """Decomposes a voice query into sequential tracks and runs independent tracks concurrently.

    All Gemini calls (planning, validation, goal-checking) run truly in parallel across
    independent tracks. Physical desktop input is serialized via a shared ``threading.Lock``,
    screen mutations bump a shared ``ScreenState`` version so tracks never click stale
    coordinates on the wrong window, each parallel track gets a non-overlapping screen zone
    (and automatic resize/drag tiling above the Dock), and a final global goal audit verifies
    EVERY clause of the user's original query before declaring ``success=True``.
    """

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain,
        executor: ActionExecutor | None = None,
        screenshot_fn: Callable[[], Screenshot] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        window_layout_fn: Callable[[str], int] | None = None,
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
        """Transcribe audio and execute the decomposed track graph."""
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
        is_parallel: bool,
    ) -> TrackSummary:
        track_dir = (run_dir / "tracks" / track.track_id) if (run_dir is not None and is_parallel) else run_dir
        prefix = f"[{track.track_id} | {track.name}]" if is_parallel else ""
        agent = AuraAgent(
            config=self.config,
            brain=self.brain,
            executor=self.executor,
            screenshot_fn=self.screenshot_fn,
            sleep_fn=self.sleep_fn,
            input_lock=input_lock,
            screen_state=screen_state,
            window_layout_fn=self.window_layout_fn,
            assigned_zone=assigned_zone,
            log_prefix=prefix,
            run_dir_override=track_dir,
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

    def run(self, command: str) -> RunSummary:
        """Analyze command into tracks, keep windows visible, execute concurrently, and audit full goal."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        # Start from a clean, non-fullscreen desktop so Dock and active apps are visible
        if self.window_layout_fn is not None:
            self.window_layout_fn("initial desktop setup")

        initial_shot = self.screenshot_fn()
        print("[analyzer] Analyzing command for parallel execution tracks...")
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
            track_summary = self._run_track(tracks[0], run_dir, None, None, is_parallel=False)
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
                        is_parallel=True,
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
                    is_parallel=True,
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
