"""Context analyzer & parallel track executor for Aura."""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from aura.agent import AuraAgent
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain
from aura.schemas import (
    ActionCommand,
    AttemptRecord,
    RunSummary,
    TaskTrack,
    TrackSummary,
)
from aura.screen import Screenshot, capture_screenshot


class ParallelExecutor:
    """Decomposes a voice query into sequential tracks and runs independent tracks concurrently.

    All Gemini calls (planning, validation, goal-checking) run truly in parallel across
    independent tracks, while physical desktop input (mouse/keyboard) is serialized via a
    shared ``threading.Lock`` so tracks never fight over the cursor or interrupt typing.
    """

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain,
        executor: ActionExecutor | None = None,
        screenshot_fn: Callable[[], Screenshot] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.brain = brain
        self.executor = executor or ActionExecutor(
            dry_run=config.dry_run,
            move_duration=config.mouse_move_duration,
        )
        self.screenshot_fn = screenshot_fn or capture_screenshot
        self.sleep_fn = sleep_fn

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
        *,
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
        """Analyze command into tracks and execute independent tracks concurrently."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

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
        print(f"[analyzer] Identified {len(tracks)} track(s):")
        for track in tracks:
            deps = f" (after {', '.join(track.depends_on)})" if track.depends_on else " (parallel)"
            print(f"  - {track.track_id}: {track.name}{deps} -> {track.goal}")

        # Single-track fast path (zero locking or threading overhead)
        if not is_parallel:
            track_summary = self._run_track(tracks[0], run_dir, None, is_parallel=False)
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

        # Multi-track DAG scheduler with shared input_lock
        input_lock = threading.Lock()
        track_ids = {t.track_id for t in tracks}
        pending: dict[str, TaskTrack] = {t.track_id: t for t in tracks}
        results: dict[str, TrackSummary] = {}
        running: dict[Future[TrackSummary], str] = {}

        with ThreadPoolExecutor(max_workers=len(tracks)) as pool:
            while pending or running:
                # Launch all tracks whose dependencies have finished (ignore unknown dep IDs safely)
                ready_ids = [
                    tid
                    for tid, track in pending.items()
                    if all(dep not in track_ids or dep in results for dep in track.depends_on)
                ]

                if not ready_ids and not running:
                    # Cycle guard: break deadlock by running remaining tracks sequentially order
                    next_id = next(iter(pending))
                    ready_ids = [next_id]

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
                    fut = pool.submit(self._run_track, track, run_dir, input_lock, is_parallel=True)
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

        all_ok = all(ts.success for ts in ordered_tracks)
        succeeded_count = sum(1 for ts in ordered_tracks if ts.success)
        final_message = (
            f"Completed {succeeded_count}/{len(ordered_tracks)} parallel track(s) "
            f"({len(all_completed)} total subtask(s))."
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
