"""Baseline Skydive loop controller: transcribe -> [plan -> execute -> validate]*."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain
from aura.schemas import ActionCommand, ActionType, AttemptRecord, RunSummary, ValidationResult
from aura.screen import Screenshot, capture_screenshot


class AuraAgent:
    """Orchestrates the 4-step baseline single-screen voice-to-action loop."""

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
        """Step (i): transcribe audio command, then execute the screenshot loop."""
        print("[i] Transcribing voice command...")
        transcript = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type)
        print(f"[i] Transcript: {transcript}")
        return self.run(transcript)

    def run(self, command: str) -> RunSummary:
        """Run steps (ii) -> (iii) -> (iv), retrying up to max_retries on validation failure."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")

        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        attempts: list[AttemptRecord] = []
        previous_action: ActionCommand | None = None
        previous_validation: ValidationResult | None = None
        success = False
        final_message = ""

        for attempt_num in range(1, self.config.max_retries + 1):
            print(f"\n--- Attempt {attempt_num}/{self.config.max_retries} ---")

            # Step (ii): Capture current screen & generate execution command JSON
            before = self.screenshot_fn()
            before_path = self._save_image(run_dir, f"attempt_{attempt_num}_before.png", before)

            print("[ii] Sending screenshot + command to vision model...")
            action = self.brain.plan_action(
                before,
                command,
                attempt=attempt_num,
                previous_action=previous_action,
                previous_validation=previous_validation,
            )
            action_path = self._save_text(
                run_dir,
                f"attempt_{attempt_num}_action.json",
                action.model_dump_json(indent=2) + "\n",
            )
            print(f"[ii] Planned action JSON: {action.action.value} -> {action.target_description}")

            # Handle early-exit actions from the planner
            if action.action == ActionType.DONE:
                execution = self.executor.execute(action)
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_num,
                        action=action,
                        execution=execution,
                        before_image=before_path,
                        action_file=action_path,
                    )
                )
                success = True
                final_message = f"Task already complete: {action.reasoning}"
                break

            if action.action == ActionType.CANNOT_COMPLETE:
                execution = self.executor.execute(action)
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_num,
                        action=action,
                        execution=execution,
                        before_image=before_path,
                        action_file=action_path,
                    )
                )
                success = False
                final_message = f"Cannot complete from current screen: {action.reasoning}"
                break

            # Step (iii): Execute the JSON command locally
            print("[iii] Executing action...")
            execution = self.executor.execute(action)
            print(f"[iii] {execution.message}")

            # Give the OS UI a brief moment to settle before capturing the after screenshot
            if not self.config.dry_run and self.config.action_settle_seconds > 0:
                self.sleep_fn(self.config.action_settle_seconds)

            # Step (iv): Capture post-action screenshot & validate completion
            after = self.screenshot_fn()
            after_path = self._save_image(run_dir, f"attempt_{attempt_num}_after.png", after)

            print("[iv] Validating action result against updated screenshot...")
            validation = self.brain.validate_action(before, after, command, action)
            validation_path = self._save_text(
                run_dir,
                f"attempt_{attempt_num}_validation.json",
                validation.model_dump_json(indent=2) + "\n",
            )
            print(f"[iv] Validation success={validation.success}: {validation.reason}")

            attempts.append(
                AttemptRecord(
                    attempt=attempt_num,
                    action=action,
                    execution=execution,
                    validation=validation,
                    before_image=before_path,
                    after_image=after_path,
                    action_file=action_path,
                    validation_file=validation_path,
                )
            )

            if validation.success:
                success = True
                final_message = f"Succeeded on attempt {attempt_num}: {validation.reason}"
                break

            if validation.suggestion:
                print(f"[iv] Next-attempt suggestion: {validation.suggestion}")
            previous_action = action
            previous_validation = validation
            final_message = (
                f"Failed after {attempt_num} attempt(s). Last reason: {validation.reason}"
            )

        summary = RunSummary(
            transcript=command,
            success=success,
            attempts=attempts,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary
