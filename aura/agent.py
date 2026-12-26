"""Multi-subtask Skydive loop: transcribe -> [plan sequence -> execute & verify each -> replan from failure]*."""

from __future__ import annotations

import time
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
    RunSummary,
)
from aura.screen import Screenshot, capture_screenshot


class AuraAgent:
    """Orchestrates voice transcription, multi-subtask planning, per-step validation, and replanning."""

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

    @staticmethod
    def _save_image(run_dir: Path | None, filename: str, shot: Screenshot) -> str | None:
        if run_dir is None:
            return None
        return str(shot.save(run_dir / filename))

    def run_from_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> RunSummary:
        """Step (i): transcribe audio command, then execute the multi-subtask screenshot loop."""
        print("[i] Transcribing voice command...")
        transcript = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type)
        print(f"[i] Transcript: {transcript}")
        return self.run(transcript)

    def run(self, command: str) -> RunSummary:
        """Plan all subtasks, execute and validate each one, and replan from any failed step."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        attempts: list[AttemptRecord] = []
        completed_steps: list[ActionCommand] = []
        plan_files: list[str] = []
        failure_context: FailureContext | None = None
        remaining_work: str | None = None
        global_attempt = 0
        success = False
        final_message = ""

        failure_rounds = 0
        round_num = 0
        max_rounds = self.config.max_retries + 20  # generous cap for multi-screen transitions
        last_after_shot: Screenshot | None = None

        while round_num < max_rounds:
            round_num += 1
            print(
                f"\n=== Planning Round {round_num} "
                f"(failures: {failure_rounds}/{self.config.max_retries}) ==="
            )

            # Step (ii): Capture current screen (or reuse latest after-screenshot) and plan remaining subtasks
            planning_shot = last_after_shot if last_after_shot is not None else self.screenshot_fn()
            print("[ii] Sending screenshot + command to vision model for multi-step plan...")
            plan = self.brain.plan_actions(
                planning_shot,
                command,
                round_number=round_num,
                completed_steps=completed_steps or None,
                failure_context=failure_context,
                remaining_work=remaining_work,
            )

            plan_path = self._save_text(
                run_dir,
                f"round_{round_num}_plan.json",
                plan.model_dump_json(indent=2, exclude_none=True) + "\n",
            )
            if plan_path is not None:
                plan_files.append(plan_path)

            total_steps = len(plan.steps)
            print(f"[ii] Planned {total_steps} subtask(s) for goal: {plan.overall_goal}")
            for idx, step in enumerate(plan.steps, start=1):
                detail = f" text={step.text!r}" if step.text else ""
                coords = f" ({step.x}, {step.y})" if step.x is not None and step.y is not None else ""
                fresh_tag = " [needs fresh screen]" if step.needs_fresh_screen else ""
                print(
                    f"     {idx}. {step.action.value}{coords}{detail}{fresh_tag} "
                    f"-> {step.target_description}"
                )

            if total_steps == 0:
                success = True
                final_message = "No remaining subtasks planned; task complete."
                break

            round_failed = False
            needs_reground = False
            aborted = False
            last_after_shot = planning_shot

            pointer_actions = (
                ActionType.MOVE,
                ActionType.CLICK,
                ActionType.DOUBLE_CLICK,
                ActionType.RIGHT_CLICK,
            )

            for step_idx, step in enumerate(plan.steps, start=1):
                # Re-ground on a fresh screenshot before executing a step whose target wasn't visible yet
                ungrounded_pointer = step.action in pointer_actions and (step.x is None or step.y is None)
                if step_idx > 1 and (step.needs_fresh_screen or ungrounded_pointer):
                    print(
                        f"\n[ii] Subtask {step_idx}/{total_steps} ({step.target_description}) "
                        "needs the updated screen; re-grounding remaining subtasks..."
                    )
                    failure_context = None
                    needs_reground = True
                    break

                global_attempt += 1
                prefix = f"round_{round_num}_step_{step_idx}"
                print(f"\n--- Round {round_num} | Subtask {step_idx}/{total_steps}: {step.action.value} ---")

                # Capture fresh before-screenshot (reuse latest after-screenshot so step 1 matches planning)
                before = last_after_shot if last_after_shot is not None else self.screenshot_fn()
                before_path = self._save_image(run_dir, f"{prefix}_before.png", before)
                action_path = self._save_text(
                    run_dir,
                    f"{prefix}_action.json",
                    step.model_dump_json(indent=2, exclude_none=True) + "\n",
                )

                # Early-exit terminal actions
                if step.action == ActionType.DONE:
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
                    completed_steps.append(step)
                    success = True
                    final_message = f"Task complete (round {round_num}, step {step_idx}): {step.reasoning}"
                    aborted = True
                    break

                if step.action == ActionType.CANNOT_COMPLETE:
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
                    success = False
                    final_message = f"Cannot complete from current screen: {step.reasoning}"
                    aborted = True
                    break

                # Step (iii): Execute this subtask
                print(f"[iii] Executing subtask {step_idx}/{total_steps}...")
                execution = self.executor.execute(step)
                print(f"[iii] {execution.message}")

                if not self.config.dry_run and self.config.action_settle_seconds > 0:
                    self.sleep_fn(self.config.action_settle_seconds)

                # Step (iv): Capture updated screenshot & verify THIS subtask
                after = self.screenshot_fn()
                after_path = self._save_image(run_dir, f"{prefix}_after.png", after)

                print(f"[iv] Validating subtask {step_idx}/{total_steps} against updated screenshot...")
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
                print(f"[iv] Subtask {step_idx} validation success={validation.success}: {validation.reason}")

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
                    failure_rounds += 1
                    if validation.suggestion:
                        print(f"[iv] Replan suggestion: {validation.suggestion}")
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
                    if failure_rounds >= self.config.max_retries:
                        print(f"[iv] Reached max failure limit ({self.config.max_retries}); stopping.")
                        aborted = True
                    else:
                        print(
                            f"[iv] Stopping round {round_num} at subtask {step_idx}; "
                            "will replan from where it failed."
                        )
                    break

                completed_steps.append(step)
                last_after_shot = after

            if aborted:
                break

            if not round_failed and not needs_reground:
                print("\n[iv] Auditing overall goal completion against full user command...")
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
                print(f"[iv] Overall goal complete={goal_check.complete}: {goal_check.reason}")

                if goal_check.complete:
                    success = True
                    final_message = (
                        f"Completed all {len(completed_steps)} subtask(s) in {round_num} planning round(s)."
                    )
                    break

                remaining_work = goal_check.remaining_work or goal_check.reason
                failure_context = None
                print(f"[ii] Remaining work detected: {remaining_work}")
                print("[ii] Continuing to next planning round...")
                final_message = (
                    f"Stopped after max planning rounds ({max_rounds}). Remaining work: {remaining_work}"
                )

        summary = RunSummary(
            transcript=command,
            success=success,
            completed_steps=completed_steps,
            plan_files=plan_files,
            attempts=attempts,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary
