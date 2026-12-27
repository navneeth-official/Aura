"""Multi-subtask Skydive loop: transcribe -> [plan sequence -> execute & verify each -> replan from failure]*."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain
from aura.schemas import (
    ActionCommand,
    ActionType,
    AttemptRecord,
    FailureContext,
    NormalizedBox,
    RunSummary,
    ValidationResult,
)
from aura.screen import Screenshot, capture_screenshot


@dataclass
class ScreenState:
    """Thread-safe counter tracking when any parallel track mutates the shared desktop."""

    version: int = 0

    def bump(self) -> int:
        self.version += 1
        return self.version


def _should_tile_after(step: ActionCommand) -> bool:
    """Return True only when a subtask is likely to open, close, compose, or change a window."""
    if step.action == ActionType.HOTKEY and step.keys:
        lower_keys = {k.strip().lower() for k in step.keys}
        return bool(lower_keys & {"q", "w", "m", "f", "n"})
    if step.action == ActionType.DOUBLE_CLICK:
        return True
    if step.action == ActionType.CLICK:
        desc = (step.target_description + " " + step.reasoning).lower()
        # Avoid dragging/re-tiling on routine in-app clicks (tabs, photos, dismiss menu, input fields)
        if any(
            skip in desc
            for skip in ("dismiss", "empty space", "tab", "photo", "sidebar", "library", "song", "search bar", "to field", "subject", "address bar")
        ):
            return False
        return any(
            word in desc
            for word in ("dock", "launch", "open ", "compose", "new message", "profile", "close button", "fullscreen", "quit")
        )
    return False


def _action_signature(step: ActionCommand) -> str:
    """Normalized signature used to detect unproductive repetitive action loops (e.g. infinite scrolling)."""
    if step.action == ActionType.SCROLL:
        direction = "down" if (step.scroll_amount or 0) <= 0 else "up"
        return f"scroll:{direction}"
    if step.action == ActionType.WAIT:
        return "wait"
    if step.action == ActionType.PRESS and step.key:
        return f"press:{step.key.lower()}"
    return f"{step.action.value}:{(step.target_description or '').strip().lower()[:40]}"


class AuraAgent:
    """Orchestrates planning, per-step execution & visual validation, and replanning for one track."""

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain,
        executor: ActionExecutor | None = None,
        screenshot_fn: Callable[[], Screenshot] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        input_lock: threading.Lock | None = None,
        screen_state: ScreenState | None = None,
        window_layout_fn: Callable[[str], int] | None = None,
        assigned_zone: NormalizedBox | None = None,
        log_prefix: str = "",
        run_dir_override: Path | None = None,
        cancel_event: threading.Event | None = None,
        interrupt_event: threading.Event | None = None,
        step_callback: Callable[[str], None] | None = None,
        speak_fn: Callable[[str], None] | None = None,
        ask_user_fn: Callable[[str], str | None] | None = None,
        subtitle_fn: Callable[[str, str], None] | None = None,
        observations: list[str] | None = None,
    ) -> None:
        self.config = config
        self.brain = brain
        self.executor = executor or ActionExecutor(
            dry_run=config.dry_run,
            move_duration=config.mouse_move_duration,
        )
        self.screenshot_fn = screenshot_fn or capture_screenshot
        self.sleep_fn = sleep_fn
        self.input_lock = input_lock
        self.screen_state = screen_state
        self.window_layout_fn = window_layout_fn
        self.assigned_zone = assigned_zone
        self.log_prefix = log_prefix
        self.run_dir_override = run_dir_override
        self.cancel_event = cancel_event
        self.interrupt_event = interrupt_event
        self.step_callback = step_callback
        self.speak_fn = speak_fn
        self.ask_user_fn = ask_user_fn
        self.subtitle_fn = subtitle_fn
        self.observations: list[str] = observations if observations is not None else []

    def _speak(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        if self.speak_fn is not None:
            try:
                self.speak_fn(clean)
            except Exception:
                pass
        elif self.subtitle_fn is not None:
            try:
                self.subtitle_fn("AURA", clean)
            except Exception:
                pass

    def _log(self, msg: str) -> None:
        if not self.log_prefix:
            print(msg)
            return
        for line in msg.splitlines():
            if line:
                print(f"{self.log_prefix} {line}")
            else:
                print("")

    def _create_run_dir(self) -> Path | None:
        if not self.config.save_artifacts:
            return None
        if self.run_dir_override is not None:
            self.run_dir_override.mkdir(parents=True, exist_ok=True)
            return self.run_dir_override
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

    @staticmethod
    def _save_image(run_dir: Path | None, filename: str, shot: Screenshot) -> str | None:
        if run_dir is None:
            return None
        return str(shot.save(run_dir / filename))

    def _acquire_input(self) -> None:
        if self.input_lock is not None:
            self.input_lock.acquire()

    def _release_input(self) -> None:
        if self.input_lock is not None and self.input_lock.locked():
            try:
                self.input_lock.release()
            except RuntimeError:
                pass

    def _current_screen_version(self) -> int:
        return self.screen_state.version if self.screen_state is not None else 0

    def _bump_screen_version(self) -> None:
        if self.screen_state is not None:
            self.screen_state.bump()

    def run_from_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> RunSummary:
        """Step (i): transcribe audio command, then execute the multi-subtask screenshot loop."""
        self._log("[i] Transcribing voice command...")
        transcript = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type)
        self._log(f"[i] Transcript: {transcript}")
        return self.run(transcript)

    def run(
        self,
        command: str,
        *,
        initial_completed_steps: list[ActionCommand] | None = None,
    ) -> RunSummary:
        """Plan all subtasks, execute and validate each one, and replan until complete.

        When ``config.max_retries == 0``, retries indefinitely until the task completes
        or the planner explicitly returns ``cannot_complete`` (insufficient info / ambiguous screenshot).
        If ``interrupt_event`` is set mid-run, exits cleanly with ``interrupted=True`` and all
        ``completed_steps`` preserved so the executor can preempt and resume later.
        """
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        attempts: list[AttemptRecord] = []
        completed_steps: list[ActionCommand] = list(initial_completed_steps) if initial_completed_steps else []
        plan_files: list[str] = []
        failure_context: FailureContext | None = None
        remaining_work: str | None = None
        global_attempt = 0
        success = False
        interrupted = False
        final_message = ""

        failure_rounds = 0
        ambiguity_retries = 0
        round_num = 0
        last_action_sig: str | None = None
        repeat_streak = 0
        recent_actions: list[str] = []
        unlimited_retries = self.config.max_retries == 0
        max_rounds = None if unlimited_retries else (self.config.max_retries + 20)
        last_after_shot: Screenshot | None = None

        while max_rounds is None or round_num < max_rounds:
            if self.cancel_event is not None and self.cancel_event.is_set():
                final_message = "Stopped by user."
                break
            if self.interrupt_event is not None and self.interrupt_event.is_set():
                interrupted = True
                final_message = "Paused for mid-execution user modification."
                break
            round_num += 1
            retry_label = (
                f"failures: {failure_rounds} (unlimited)"
                if unlimited_retries
                else f"failures: {failure_rounds}/{self.config.max_retries}"
            )
            self._log(f"\n=== Planning Round {round_num} ({retry_label}) ===")
            if self.step_callback is not None:
                self.step_callback(f"Planning round {round_num}...")

            # Snapshot screen version before planning so we detect if another parallel track moved the screen
            if self.screen_state is not None and self.input_lock is not None:
                with self.input_lock:
                    planning_shot = self.screenshot_fn()
                    planned_version = self._current_screen_version()
            else:
                planning_shot = last_after_shot if last_after_shot is not None else self.screenshot_fn()
                planned_version = self._current_screen_version()

            self._log("[ii] Sending screenshot + goal to vision model for multi-step plan...")
            plan = self.brain.plan_actions(
                planning_shot,
                command,
                round_number=round_num,
                completed_steps=completed_steps or None,
                failure_context=failure_context,
                remaining_work=remaining_work,
                assigned_zone=self.assigned_zone,
            )

            plan_path = self._save_text(
                run_dir,
                f"round_{round_num}_plan.json",
                plan.model_dump_json(indent=2, exclude_none=True) + "\n",
            )
            if plan_path is not None:
                plan_files.append(plan_path)

            total_steps = len(plan.steps)
            self._log(f"[ii] Planned {total_steps} subtask(s) for goal: {plan.overall_goal}")
            for idx, step in enumerate(plan.steps, start=1):
                detail = f" text={step.text!r}" if step.text else ""
                if step.action == ActionType.DRAG and step.end_x is not None and step.end_y is not None:
                    coords = f" ({step.x}, {step.y}) -> ({step.end_x}, {step.end_y})"
                elif step.x is not None and step.y is not None:
                    coords = f" ({step.x}, {step.y})"
                else:
                    coords = ""
                fresh_tag = " [needs fresh screen]" if step.needs_fresh_screen else ""
                self._log(
                    f"     {idx}. {step.action.value}{coords}{detail}{fresh_tag} "
                    f"-> {step.target_description}"
                )

            if total_steps == 0:
                last_after_shot = planning_shot
                round_failed = False
                needs_reground = False
                aborted = False
            else:
                round_failed = False
                needs_reground = False
                aborted = False
                last_after_shot = planning_shot
                holding_focus_lock = False

                pointer_actions = (
                    ActionType.MOVE,
                    ActionType.CLICK,
                    ActionType.DOUBLE_CLICK,
                    ActionType.RIGHT_CLICK,
                )

                try:
                    for step_idx, step in enumerate(plan.steps, start=1):
                        if self.cancel_event is not None and self.cancel_event.is_set():
                            final_message = "Stopped by user."
                            aborted = True
                            break
                        if self.interrupt_event is not None and self.interrupt_event.is_set():
                            interrupted = True
                            final_message = "Paused for mid-execution user modification."
                            aborted = True
                            break
                        # Re-ground on a fresh screenshot before executing a step whose target wasn't visible yet
                        # or any pointer click immediately after a scroll (coordinates shifted!).
                        ungrounded_pointer = step.action in pointer_actions and (step.x is None or step.y is None)
                        prev_was_scroll = (
                            step_idx > 1
                            and plan.steps[step_idx - 2].action == ActionType.SCROLL
                            and step.action in pointer_actions
                        )
                        if step_idx > 1 and (step.needs_fresh_screen or ungrounded_pointer or prev_was_scroll):
                            if holding_focus_lock:
                                self._release_input()
                                holding_focus_lock = False
                            reason_note = (
                                "follows a scroll; re-grounding on scrolled screenshot..."
                                if prev_was_scroll
                                else "needs the updated screen; re-grounding remaining subtasks..."
                            )
                            self._log(f"\n[ii] Subtask {step_idx}/{total_steps} ({step.target_description}) {reason_note}")
                            failure_context = None
                            needs_reground = True
                            break

                        global_attempt += 1
                        prefix = f"round_{round_num}_step_{step_idx}"
                        self._log(f"\n--- Round {round_num} | Subtask {step_idx}/{total_steps}: {step.action.value} ---")
                        if self.step_callback is not None:
                            self.step_callback(f"{step.action.value} · {step.target_description}")

                        # Early-exit terminal actions
                        if step.action in (ActionType.DONE, ActionType.CANNOT_COMPLETE):
                            if holding_focus_lock:
                                self._release_input()
                                holding_focus_lock = False
                            before = last_after_shot if last_after_shot is not None else self.screenshot_fn()
                            before_path = self._save_image(run_dir, f"{prefix}_before.png", before)
                            action_path = self._save_text(
                                run_dir,
                                f"{prefix}_action.json",
                                step.model_dump_json(indent=2, exclude_none=True) + "\n",
                            )
                            execution = self.executor.execute(step)
                            attempts.append(
                                AttemptRecord(
                                    attempt=global_attempt,
                                    round_number=round_num,
                                    step_number=step_idx,
                                    total_steps_in_round=total_steps,
                                    action=step,
                                    execution=execution,
                                    before_image=before_path,
                                    action_file=action_path,
                                )
                            )
                            if step.action == ActionType.DONE:
                                # Never trust planner's DONE blindly without checking the actual overall goal!
                                last_after_shot = before
                                break
                            category = step.failure_category or "ambiguous_screenshot"
                            if (
                                step.failure_category == "ambiguous_screenshot"
                                and ambiguity_retries < self.config.max_ambiguity_retries
                            ):
                                ambiguity_retries += 1
                                self._log(
                                    f"[iv] Ambiguous screenshot reported ({ambiguity_retries}/{self.config.max_ambiguity_retries}); "
                                    "refreshing view and retrying before moving on..."
                                )
                                if self.window_layout_fn is not None:
                                    self.window_layout_fn("ambiguity retry")
                                if not self.config.dry_run:
                                    self.sleep_fn(1.0)
                                last_after_shot = self.screenshot_fn()
                                failure_context = FailureContext(
                                    failed_step=step,
                                    validation=ValidationResult(
                                        success=False,
                                        reason=step.reasoning,
                                        suggestion="Re-inspect the refreshed full-size screenshot and continue completing this task.",
                                    ),
                                    remaining_steps=[],
                                )
                                needs_reground = True
                                break
                            success = False
                            final_message = f"Cannot complete ({category}): {step.reasoning}"
                            aborted = True
                            break

                        # If this step is a click directly followed by an atomic TYPE subtask, hold input_lock
                        # across both so no parallel track can steal focus before the full text finishes typing.
                        next_is_type = (
                            step_idx < total_steps
                            and plan.steps[step_idx].action == ActionType.TYPE
                            and step.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK)
                        )

                        if not holding_focus_lock:
                            self._acquire_input()
                            holding_focus_lock = True

                        # Staleness guard: if another parallel track mutated the desktop while we were planning,
                        # DO NOT click stale coordinates on the wrong window — release lock and replan fresh!
                        if (
                            self.screen_state is not None
                            and step.action in pointer_actions
                            and self._current_screen_version() != planned_version
                        ):
                            self._release_input()
                            holding_focus_lock = False
                            self._log(
                                "[parallel] Screen changed while planning (another track acted); "
                                "re-planning on fresh screenshot so we never click the wrong app."
                            )
                            failure_context = None
                            needs_reground = True
                            break

                        try:
                            # Capture fresh before-screenshot right when we own desktop input
                            if self.input_lock is not None:
                                before = self.screenshot_fn()
                            else:
                                before = last_after_shot if last_after_shot is not None else self.screenshot_fn()

                            before_path = self._save_image(run_dir, f"{prefix}_before.png", before)
                            action_path = self._save_text(
                                run_dir,
                                f"{prefix}_action.json",
                                step.model_dump_json(indent=2, exclude_none=True) + "\n",
                            )

                            # Step (iii): Execute this atomic subtask (full TYPE string runs in one go)
                            self._log(f"[iii] Executing subtask {step_idx}/{total_steps}...")
                            execution = self.executor.execute(step)
                            if step.action == ActionType.SPEAK and (step.text or step.reasoning):
                                self._speak(step.text or step.reasoning)
                            self._log(f"[iii] {execution.message}")

                            if execution.executed:
                                self._bump_screen_version()
                                planned_version = self._current_screen_version()

                            if not self.config.dry_run and self.config.action_settle_seconds > 0 and step.action != ActionType.SPEAK:
                                self.sleep_fn(self.config.action_settle_seconds)

                            # Keep all open apps un-fullscreened and neatly tiled above the Dock
                            if (
                                self.window_layout_fn is not None
                                and execution.executed
                                and _should_tile_after(step)
                            ):
                                if not self.config.dry_run:
                                    self.sleep_fn(1.0)
                                arranged = self.window_layout_fn(
                                    f"after {step.action.value}: {step.target_description}"
                                )
                                if arranged > 0:
                                    self._bump_screen_version()
                                    planned_version = self._current_screen_version()

                            # Step (iv): Capture updated screenshot while still owning input lock
                            after = self.screenshot_fn()
                            after_path = self._save_image(run_dir, f"{prefix}_after.png", after)
                        finally:
                            # Release input lock before slow visual validation UNLESS next step is TYPE
                            if not next_is_type and holding_focus_lock:
                                self._release_input()
                                holding_focus_lock = False

                        self._log(f"[iv] Validating subtask {step_idx}/{total_steps} against updated screenshot...")
                        validation = self.brain.validate_action(
                            before,
                            after,
                            command,
                            step,
                            step_number=step_idx,
                            total_steps=total_steps,
                        )
                        validation_path = self._save_text(
                            run_dir,
                            f"{prefix}_validation.json",
                            validation.model_dump_json(indent=2) + "\n",
                        )
                        self._log(f"[iv] Subtask {step_idx} validation success={validation.success}: {validation.reason}")
                        if validation.observation:
                            obs = validation.observation.strip()
                            if obs and obs not in self.observations:
                                self.observations.append(obs)
                                self._log(f"[obs] Noted: {obs}")

                        attempts.append(
                            AttemptRecord(
                                attempt=global_attempt,
                                round_number=round_num,
                                step_number=step_idx,
                                total_steps_in_round=total_steps,
                                action=step,
                                execution=execution,
                                validation=validation,
                                before_image=before_path,
                                after_image=after_path,
                                action_file=action_path,
                                validation_file=validation_path,
                            )
                        )

                        if not validation.success:
                            if holding_focus_lock:
                                self._release_input()
                                holding_focus_lock = False
                            failure_rounds += 1
                            if validation.suggestion:
                                self._log(f"[iv] Replan suggestion: {validation.suggestion}")
                            failure_context = FailureContext(
                                failed_step=step,
                                validation=validation,
                                remaining_steps=plan.steps[step_idx:],
                            )
                            final_message = (
                                f"Failed at round {round_num}, subtask {step_idx}/{total_steps} "
                                f"({step.action.value}). Last reason: {validation.reason}"
                            )
                            last_after_shot = after
                            round_failed = True
                            if not unlimited_retries and failure_rounds >= self.config.max_retries:
                                self._log(f"[iv] Reached configured max failure limit ({self.config.max_retries}); stopping.")
                                aborted = True
                            else:
                                self._log(
                                    f"[iv] Stopping round {round_num} at subtask {step_idx}; "
                                    "replanning from where it failed..."
                                )
                            break

                        sig = _action_signature(step)
                        recent_actions.append(sig)
                        if sig == last_action_sig:
                            repeat_streak += 1
                        else:
                            last_action_sig = sig
                            repeat_streak = 1

                        completed_steps.append(step)
                        last_after_shot = after
                finally:
                    if holding_focus_lock:
                        self._release_input()
                        holding_focus_lock = False

            if aborted:
                break

            if not round_failed and not needs_reground:
                self._log("\n[iv] Auditing overall goal completion against full assigned goal...")
                goal_check = self.brain.check_goal_complete(
                    last_after_shot,
                    command,
                    completed_steps,
                )
                self._save_text(
                    run_dir,
                    f"round_{round_num}_goal_check.json",
                    goal_check.model_dump_json(indent=2) + "\n",
                )
                self._log(f"[iv] Overall goal complete={goal_check.complete}: {goal_check.reason}")

                if goal_check.complete:
                    success = True
                    final_message = (
                        f"Completed all {len(completed_steps)} subtask(s) in {round_num} planning round(s)."
                    )
                    break

                remaining_work = goal_check.remaining_work or goal_check.reason
                failure_context = None

                # Mid-execution anti-loop watchdog: NEVER repeat scroll/wait forever (e.g. 43 rounds!)
                mid_think = getattr(self.brain, "think_mid_execution", None)
                if (
                    self.config.enable_thinking
                    and mid_think is not None
                    and last_action_sig is not None
                    and repeat_streak >= self.config.max_repeat_action_streak
                ):
                    reason = (
                        f"Repeated '{last_action_sig}' {repeat_streak} times in a row without completing the goal"
                    )
                    self._log(f"\n[think] Loop detected: {reason}. Re-evaluating strategy...")
                    thought = mid_think(
                        last_after_shot,
                        command,
                        completed_steps=completed_steps,
                        observations=self.observations,
                        recent_actions=recent_actions,
                        reason=reason,
                    )
                    self._log(f"[think] Decision action={thought.action}: {thought.strategy_summary}")
                    if thought.action == "stop_and_report":
                        if thought.spoken_message:
                            self._speak(thought.spoken_message)
                        final_message = thought.spoken_message or f"Stopped after {reason}."
                        break
                    if thought.action == "ask_user":
                        prompt_text = thought.spoken_message or thought.question_for_user or (
                            f"I've repeated '{last_action_sig}' {repeat_streak} times without finishing. "
                            "Should I try a different approach or stop and tell you what I saw?"
                        )
                        answer = self.ask_user_fn(prompt_text) if self.ask_user_fn is not None else None
                        if answer is None:
                            self._speak(prompt_text)
                            final_message = prompt_text
                            break
                        ans_lower = answer.lower()
                        if any(tok in ans_lower for tok in ("stop", "cancel", "abort", "no", "enough", "just give", "already saw", "already seen")):
                            obs_summary = "; ".join(self.observations) if self.observations else "no matching items were captured yet"
                            msg = f"Okay, stopping. So far I saw: {obs_summary}."
                            self._speak(msg)
                            final_message = msg
                            break
                        if any(tok in ans_lower for tok in ("yes", "sure", "okay", "ok", "go ahead", "please")) and thought.refined_goal:
                            command = thought.refined_goal
                        else:
                            command = answer
                        remaining_work = command
                        repeat_streak = 0
                        last_action_sig = None
                        self._log(f"[think] Switched goal based on your answer -> {command}")
                        continue
                    if thought.action == "switch_strategy" and thought.refined_goal:
                        if thought.spoken_message:
                            self._speak(thought.spoken_message)
                        command = thought.refined_goal
                        remaining_work = command
                        repeat_streak = 0
                        last_action_sig = None
                        self._log(f"[think] Switching strategy automatically -> {command}")
                        continue

                self._log(f"[ii] Remaining work detected: {remaining_work}")
                self._log("[ii] Continuing to next planning round...")
                final_message = (
                    f"Stopped with remaining work: {remaining_work}"
                )

        summary = RunSummary(
            transcript=command,
            success=success,
            interrupted=interrupted,
            completed_steps=completed_steps,
            observations=list(self.observations),
            plan_files=plan_files,
            attempts=attempts,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary
