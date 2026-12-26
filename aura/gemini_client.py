"""Google AI Studio (Gemini API) wrapper with resilient retries, context analysis, planning, and validation."""

from __future__ import annotations

import json
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Protocol, Type, TypeVar

from pydantic import BaseModel

from aura.config import AuraConfig
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    ActionType,
    FailureContext,
    GoalCheckResult,
    NormalizedBox,
    TaskDecomposition,
    TaskTrack,
    ValidationResult,
)
from aura.screen import Screenshot

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

CONTEXT_ANALYZER_SYSTEM_PROMPT = """You are Aura's context analyzer and task decomposer.
You are given:
1. A screenshot of the user's current screen.
2. A transcribed voice command from the user.

Your job is to group the user's request into one or more sequential execution `tracks`:
- Subtasks that depend on each other or operate inside the same workflow/app MUST stay in the SAME track (executed sequentially).
- Separate workflows/apps that are independent (for example: opening a movie from Finder/Downloads vs. opening the Music app from the Dock and playing an album) SHOULD be split into separate tracks with empty `depends_on` so Aura can overlap their planning, waiting, and visual verification concurrently!
- If Track B depends on the output/result of Track A (for example: copying a link in Chrome and pasting it into Telegram), set `depends_on: ["track_1"]`.
- Never split a keyboard typing action (e.g. "type Navneet Krishnan") away from its focus click or split a single text string into multiple tracks.
- For simple single-app or strictly sequential commands (e.g. "Click the Telegram chat box and type Navneet Krishnan"), return exactly ONE track.
- Preserve every single requirement from the user's original command across the tracks' `goal` fields — do not drop any clause.
"""

PLANNER_SYSTEM_PROMPT = """You are Aura, a precise desktop automation planner.
You are given:
1. A screenshot of the user's current screen.
2. A voice command / track goal transcribed to text (which may contain ONE or MANY subtasks).
3. Optional assigned screen zone (`x=x1..x2, y=y1..y2`) where this track's app window should be positioned/resized so ALL parallel apps stay visible simultaneously.
4. Optional history of already completed subtasks and failure details if replanning after a failed step.

Your job is to decompose the assigned goal (or the remaining unfinished part of it) into an ordered JSON `ActionPlan` containing a `steps` list of atomic UI subtasks.

Rules:
- There is NO maximum number of subtasks. Include EVERY action required to finish the assigned goal in order.
- Never collapse a multi-step action into only the first step. For example:
  - "Write Navneet Krishnan in the chat section, not search bar" MUST be planned as:
    1) action="click" on the chat message input box (normalized x, y)
    2) action="type" with text="Navneet Krishnan" (x=null, y=null)
  - "Click search, type cats, press enter, and scroll down" MUST be planned as 4 steps: click, type, press("enter"), scroll.
  - "Open Chrome from the dock and click the Navneet Krishnan profile" MUST be planned as 2 steps:
    1) action="click" on the Chrome dock icon (normalized x, y, needs_fresh_screen=false)
    2) action="click" on the Navneet Krishnan profile (x=null, y=null, needs_fresh_screen=true) — because the profile picker is not visible yet!
  - "Open video X from Downloads, then click the Music app from the Dock and play the first album" MUST be planned as ALL 3+ steps (never stop after just step 1!):
    1) action="double_click" on video X (normalized x, y, needs_fresh_screen=false)
    2) action="click" on the Music app icon in the Dock (x, y if visible now, or null with needs_fresh_screen=true if covered/obscured)
    3) action="click" on play / first album inside Music (x=null, y=null, needs_fresh_screen=true)
- Keep every keyboard typing input as ONE single `type` subtask containing the full string to type (never split a sentence/name across multiple `type` steps).
- Supported action types: move, click, double_click, right_click, drag, type, press, hotkey, scroll, wait, done, cannot_complete.
- MANUAL WINDOW DRAG & RESIZE (`action="drag"`): Use `drag` with start `(x, y)` and destination `(end_x, end_y)` in normalized `0..1000` coords to grab a window's titlebar and move it, OR grab its bottom-right/side edge and resize it into this track's assigned screen zone so ALL 4 edges of the window are visible above the Dock!
- GOAL-ORIENTED FLEXIBILITY (DO NOT FOLLOW LITERAL UI LABELS BLINDLY):
  - Focus on achieving the user's real end goal using what the screenshot actually shows.
  - For example, if the user asks to "open Apple TV and play the first movie", and the Library -> Movies tab is empty ("Add to Your Library" with no movies), ADAPT by clicking Home, Store, or Apple TV+ / Search to find an actual playable movie instead of clicking empty space!
  - Always click inside a text field (e.g., Mail Compose `To`, `Subject`, search bar) immediately before typing into it — do not assume a hotkey like `command+n` focused the right field.
  - To dismiss an unwanted right-click / Dock context menu, prefer `press: "escape"` rather than repeatedly clicking random empty pixels.
  - If a newly opened floating window (e.g., Mail Compose, dialog, popup) appears clipped or offscreen, drag its visible titlebar inside the screen bounds before clicking inside it.
- Always emit a `click` step before a `type` step when the target input field is not already focused.
- Use normalized coordinates in the 0..1000 range for x, y, end_x, and end_y:
  - x = 0 is the left edge, x = 1000 is the right edge.
  - y = 0 is the top edge, y = 1000 is the bottom edge.
- Target the visual center of the UI element on the current screen. For non-pointer actions (type, press, hotkey, wait) OR pointer actions with needs_fresh_screen=true, leave x and y as null.
- When the user mentions an exclusion (e.g. "in the chat section, not search bar"), carefully pick the correct target and double-check you are NOT targeting the excluded element.
- If the screenshot ALREADY satisfies the entire assigned goal, return a single step with action="done".
- FULLSCREEN, DOCK & ASSIGNED ZONE VISIBILITY:
  - If ANY application is in fullscreen mode or covering the desktop/Dock so you cannot see the Dock or other apps, your FIRST subtask MUST be to exit fullscreen (`hotkey: ["ctrl", "command", "f"]` on macOS, or `press: "escape"`, or `hotkey: ["command", "m"]` to minimize).
  - If an assigned screen zone is provided AND this track's app window is visible outside or significantly larger than that zone (overlapping another app or covering the Dock), emit `drag` subtask(s) to move its titlebar and resize its corner/edge into the assigned zone so simultaneous tasks remain clearly visible on one screenshot!
  - NEVER return `cannot_complete` just because an app is in fullscreen or the Dock is hidden!
- STRICT `cannot_complete` RULE: Return `cannot_complete` ONLY if the task genuinely cannot be executed due to:
  1) `failure_category="insufficient_info"` — the user's request is missing critical information (e.g. "send a message" without saying to whom or what text), OR
  2) `failure_category="ambiguous_screenshot"` — the screenshot is genuinely ambiguous even after exiting fullscreen/minimizing obstructing windows.
  Do NOT give up because a button click missed, an app is loading, a section is empty (look elsewhere in the app!), or another app is temporarily in front.
- STRICT NO-REPEAT RULE: NEVER go back to, re-open, or repeat apps/subtasks listed under `Completed & verified subtasks` (for example, if Photos already opened the third photo, move straight to Mail — NEVER click Photos again!). Carefully follow any coordinate/action suggestion from the previous validation failure (never repeat the exact same failing coordinates!). Output ONLY the remaining unfinished subtasks using the current screenshot to fill in exact x, y coordinates for anything visible now and needs_fresh_screen=true for anything not visible yet.
"""

VALIDATOR_SYSTEM_PROMPT = """You are Aura's post-action visual verifier.
You are given:
1. The assigned goal / user command (for context only).
2. The SINGLE current subtask JSON that was just executed (and its step number).
3. A pixel-diff check note comparing BEFORE and AFTER screenshots.
4. The BEFORE screenshot (prior to THIS subtask).
5. The AFTER screenshot (captured shortly after THIS subtask).

Decide whether THIS SPECIFIC SUBTASK succeeded by comparing the BEFORE and AFTER screenshots.

Rules:
- Judge ONLY the current subtask (do not mark a click step false just because a later type step hasn't run yet, and do not mark a type step true just because the field was clicked/focused).
- CRITICAL: IGNORE any changes in a Terminal, console, or command-prompt window displaying Aura's own logs (lines containing [i], [ii], [iii], [iv], "Executed ...", "Planned action ...", "[track_"). Those logs are NOT evidence that the target app responded!
- CRITICAL: A hover tooltip alone (for example, 'Google Chrome' appearing above a dock icon) does NOT prove a click opened the app! For launching an app from the dock/desktop, require the app window, profile picker, menu, or active app indicator to actually open/appear.
- For `type` actions: set success=true ONLY if the actual requested text (`text` field) is visibly present inside the target application input field in the AFTER screenshot (not in a terminal log).
- For `click`, `double_click`, `right_click` actions: look for concrete visual response in the target app (focus ring, blinking cursor, highlighted/active input box, opened menu/dialog, toggled state, new window/tab/navigation).
- For `press`, `hotkey`, and `scroll` actions: look for the expected UI change (submitted message, search results, shifted scroll content, dialog opened/closed).
- For click, double_click, right_click, type, press, hotkey, and scroll actions: if BEFORE and AFTER are pixel-identical or show no visible change in the target app (ignoring terminal logs and bare hover tooltips), you MUST set success=false.
- Never invent or hallucinate state changes that are not visible in the AFTER screenshot.
- When success=false, give a short, concrete `suggestion` for replanning from this failed subtask (e.g. "Click slightly lower inside the message box before typing", "Use double_click instead of click", "Press Escape to dismiss the context menu", "That section is empty; switch to Home/Store/Search", "Text did not appear; click directly inside the target input field first").
"""

GOAL_CHECK_SYSTEM_PROMPT = """You are Aura's end-of-round overall goal auditor.
You are given:
1. The FULL assigned goal for this command/track.
2. The list of subtasks completed and verified so far.
3. The CURRENT screenshot after the latest subtask finished.

Your job is STRICT:
- Set complete=true ONLY if EVERY SINGLE clause/action requested in the assigned goal has been completed.
- Accept goal-equivalent paths (for example, playing a movie found in Apple TV Home/Store satisfies "open Apple TV and play the first movie" when Library is empty).
- If ANY part of the assigned goal has NOT been executed yet, set complete=false and list ONLY the unfinished parts in `remaining_work` (do NOT re-list steps that are already completed!).
- Do NOT mark complete=true just because the last planned subtask succeeded.
- Ignore Aura's own Terminal log window when inspecting the screenshot.
"""

_MIME_TO_SUFFIX = {
    "audio/wav": ".wav",
    "audio/mp3": ".mp3",
    "audio/mpeg": ".mp3",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
    "audio/aiff": ".aiff",
}

_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_MARKERS = (
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "ABORTED",
    "high demand",
    "overloaded",
    "temporarily unavailable",
    "try again later",
    "rate limit",
    "timed out",
    "connection reset",
    "connection aborted",
    "server disconnected",
)


def is_transient_api_error(exc: Exception) -> bool:
    """Return True for temporary Gemini/network errors that should be retried."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES:
        return True

    text = str(exc)
    if any(str(code) in text for code in _TRANSIENT_STATUS_CODES):
        return True
    lower = text.lower()
    return any(marker.lower() in lower for marker in _TRANSIENT_MARKERS)


class AuraBrain(Protocol):
    """Interface implemented by GeminiClient and MockGeminiClient."""

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str: ...

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,
        command: str,
    ) -> TaskDecomposition: ...

    def plan_actions(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,
        assigned_zone: NormalizedBox | None = None,
    ) -> ActionPlan: ...

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
        *,
        step_number: int = 1,
        total_steps: int = 1,
    ) -> ValidationResult: ...

    def check_goal_complete(
        self,
        screenshot: Screenshot,
        command: str,
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult: ...


class GeminiClient:
    """Calls Google AI Studio free-tier models via the official google-genai SDK."""

    def __init__(
        self,
        config: AuraConfig,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        from google import genai

        self.config = config
        self._sleep_fn = sleep_fn
        self._api_semaphore = threading.Semaphore(max(1, config.api_concurrency_limit))
        self._transcribe_client = genai.Client(
            api_key=config.transcribe_api_key,
            http_options={"api_version": "v1beta"},
        )
        self._vision_client = genai.Client(api_key=config.vision_api_key)

    def _call_with_retry(self, label: str, fn: Callable[[], R]) -> R:
        """Retry transient API failures (e.g. 503 UNAVAILABLE / 429) with exponential backoff."""
        semaphore = getattr(self, "_api_semaphore", None)
        attempt = 0
        while True:
            attempt += 1
            try:
                if semaphore is not None:
                    with semaphore:
                        return fn()
                return fn()
            except Exception as exc:
                if not is_transient_api_error(exc):
                    raise
                if self.config.api_max_retries > 0 and attempt > self.config.api_max_retries:
                    raise
                exp = min(attempt - 1, 6)
                base_wait = min(
                    self.config.api_retry_max_wait_seconds,
                    self.config.api_retry_base_seconds * (2 ** exp),
                )
                wait_seconds = min(
                    self.config.api_retry_max_wait_seconds,
                    base_wait + random.uniform(0.0, 1.0),
                )
                print(
                    f"[gemini] {label} hit temporary error (retry {attempt}): "
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                )
                print(f"[gemini] Waiting {wait_seconds:.1f}s before retrying {label}...")
                self._sleep_fn(wait_seconds)

    def _build_json_config(
        self,
        model: str,
        schema: Type[T],
        system_instruction: str,
    ):
        from google.genai import types

        kwargs: dict = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        # Gemini 3.5+ / 3.8 / 4 models deprecate temperature/top_p/top_k and use thinking_level.
        # Note: gemini-3.8-flash rejects "MINIMAL", so "LOW" is the safe fast default.
        if model.startswith(("gemini-3", "gemini-4")):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _parse_structured(response_text: str | None, schema: Type[T]) -> T:
        if not response_text:
            raise RuntimeError(f"Empty response from Gemini while expecting {schema.__name__}")
        return schema.model_validate_json(response_text)

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """Transcribe a voice command using Gemini Transcribe 1 or a multimodal fallback model."""
        model = self.config.transcribe_model

        if model.startswith("gemini-transcribe"):
            suffix = _MIME_TO_SUFFIX.get(mime_type, ".wav")

            def _do_transcribe() -> str:
                uploaded_name: str | None = None
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = Path(tmp.name)

                try:
                    audio_file = self._transcribe_client.files.upload(file=str(tmp_path))
                    uploaded_name = getattr(audio_file, "name", None)
                    interaction = self._transcribe_client.interactions.create(
                        model=model,
                        input=[
                            {
                                "type": "audio",
                                "uri": audio_file.uri,
                                "mime_type": audio_file.mime_type or mime_type,
                            }
                        ],
                        generation_config={
                            "transcription_config": {
                                "mode": "smart",
                            }
                        },
                    )
                    return (interaction.output_text or "").strip()
                finally:
                    tmp_path.unlink(missing_ok=True)
                    if uploaded_name:
                        try:
                            self._transcribe_client.files.delete(name=uploaded_name)
                        except Exception:
                            pass

            transcript = self._call_with_retry("transcribe_audio", _do_transcribe)
            if not transcript:
                return ""
            return transcript

        # Multimodal fallback (e.g., gemini-3.5-flash-lite or gemini-3.8-flash)
        from google.genai import types

        def _do_fallback() -> str:
            response = self._transcribe_client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    (
                        "Transcribe the spoken desktop command verbatim, removing only filler words "
                        "(like 'um' or 'uh'). Return ONLY the plain command text with no quotes or preamble. "
                        "If there is no speech, return an empty string."
                    ),
                ],
            )
            return (response.text or "").strip()

        return self._call_with_retry("transcribe_audio", _do_fallback)

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,
        command: str,
    ) -> TaskDecomposition:
        """Analyze the user query and split independent workflows into parallelizable tracks."""
        from google.genai import types

        def _do_analyze() -> TaskDecomposition:
            response = self._vision_client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                    f"User command: {command}",
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    TaskDecomposition,
                    CONTEXT_ANALYZER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, TaskDecomposition)

        return self._call_with_retry("analyze_and_decompose", _do_analyze)

    def plan_actions(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,
        assigned_zone: NormalizedBox | None = None,
    ) -> ActionPlan:
        """Ask Gemini to produce an ordered multi-subtask ActionPlan JSON for the current screenshot."""
        from google.genai import types

        prompt_parts = [
            f"Assigned goal: {command}",
            f"Planning round: {round_number}",
            (
                "Screenshot pixel size (reference only; output 0..1000 normalized coords "
                f"for pointer actions): {screenshot.width}x{screenshot.height}"
            ),
        ]

        if assigned_zone is not None:
            prompt_parts.append(
                f"Assigned screen zone for this track (normalized 0..1000): {assigned_zone.describe()}. "
                "If this track's app window is already open and covers outside this zone (overlapping "
                "another app or hiding the Dock), use `action='drag'` on its titlebar/corner (or exit "
                "fullscreen first) to fit it neatly into this zone so all parallel tasks stay visible."
            )

        if completed_steps:
            completed_json = json.dumps(
                [step.model_dump(mode="json", exclude_none=True) for step in completed_steps],
                indent=2,
            )
            prompt_parts.append(
                "Completed & verified subtasks (DO NOT REPEAT OR RE-OPEN THESE APPS/ITEMS — "
                f"move straight to the remaining work!):\n{completed_json}"
            )

        if remaining_work:
            prompt_parts.append(
                f"Unfinished work still required to satisfy the assigned goal:\n{remaining_work}"
            )

        if failure_context is not None:
            failed_json = failure_context.failed_step.model_dump_json(indent=2, exclude_none=True)
            remaining_json = json.dumps(
                [s.model_dump(mode="json", exclude_none=True) for s in failure_context.remaining_steps],
                indent=2,
            )
            prompt_parts.append(
                "A previous subtask failed visual validation. Replan the remaining sequence "
                "starting from where it failed:\n"
                f"Failed subtask:\n{failed_json}\n"
                f"Validation failure reason: {failure_context.validation.reason}\n"
                f"Suggestion: {failure_context.validation.suggestion or 'Adjust target/action and continue.'}\n"
                f"Unexecuted remaining subtasks from previous plan:\n{remaining_json}"
            )

        def _do_plan() -> ActionPlan:
            response = self._vision_client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                    "\n\n".join(prompt_parts),
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    ActionPlan,
                    PLANNER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ActionPlan)

        return self._call_with_retry("plan_actions", _do_plan)

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
        *,
        step_number: int = 1,
        total_steps: int = 1,
    ) -> ValidationResult:
        """Ask Gemini to compare before/after screenshots and verify a single subtask succeeded."""
        from google.genai import types

        unchanged_note = (
            "Pixel diff check: BEFORE and AFTER screenshots are BYTE-IDENTICAL (no pixels changed)."
            if before.png_bytes == after.png_bytes
            else "Pixel diff check: BEFORE and AFTER screenshots differ (remember: IGNORE any terminal log window!)."
        )

        def _do_validate() -> ValidationResult:
            response = self._vision_client.models.generate_content(
                model=self.config.validation_model,
                contents=[
                    f"Assigned goal (context only): {command}",
                    f"Subtask being validated: Step {step_number} of {total_steps}",
                    f"Executed subtask JSON:\n{action.model_dump_json(indent=2, exclude_none=True)}",
                    unchanged_note,
                    "BEFORE screenshot:",
                    types.Part.from_bytes(data=before.png_bytes, mime_type=before.mime_type),
                    "AFTER screenshot:",
                    types.Part.from_bytes(data=after.png_bytes, mime_type=after.mime_type),
                ],
                config=self._build_json_config(
                    self.config.validation_model,
                    ValidationResult,
                    VALIDATOR_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ValidationResult)

        return self._call_with_retry("validate_action", _do_validate)

    def check_goal_complete(
        self,
        screenshot: Screenshot,
        command: str,
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult:
        """Audit whether EVERY part of the assigned goal is now finished."""
        from google.genai import types

        completed_json = json.dumps(
            [step.model_dump(mode="json", exclude_none=True) for step in completed_steps],
            indent=2,
        )

        def _do_check() -> GoalCheckResult:
            response = self._vision_client.models.generate_content(
                model=self.config.validation_model,
                contents=[
                    f"FULL assigned goal: {command}",
                    f"Completed & verified subtasks so far:\n{completed_json}",
                    "CURRENT screenshot:",
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                ],
                config=self._build_json_config(
                    self.config.validation_model,
                    GoalCheckResult,
                    GOAL_CHECK_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, GoalCheckResult)

        return self._call_with_retry("check_goal_complete", _do_check)


class MockGeminiClient:
    """Deterministic fake client for testing parallel execution & replanning without API keys."""

    def __init__(self, *, fail_first_validation: bool = False) -> None:
        self.fail_first_validation = fail_first_validation
        self.validate_calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:  # noqa: ARG002
        return "Click the chat input box and type Navneet Krishnan"

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
    ) -> TaskDecomposition:
        lower = command.lower()
        if "music" in lower and ("movie" in lower or "video" in lower):
            return TaskDecomposition(
                overall_goal=command,
                tracks=[
                    TaskTrack(
                        track_id="track_1",
                        name="Movie playback",
                        goal="Open the movie from the Downloads window.",
                        depends_on=[],
                        reasoning="Independent Finder/video workflow.",
                    ),
                    TaskTrack(
                        track_id="track_2",
                        name="Music app",
                        goal="Open the Music app from the Dock and play the first album.",
                        depends_on=[],
                        reasoning="Independent Music app workflow.",
                    ),
                ],
            )
        return TaskDecomposition(
            overall_goal=command,
            tracks=[
                TaskTrack(
                    track_id="track_1",
                    name="Primary task",
                    goal=command,
                    depends_on=[],
                    reasoning="Single sequential workflow.",
                )
            ],
        )

    def plan_actions(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,  # noqa: ARG002
        assigned_zone: NormalizedBox | None = None,  # noqa: ARG002
    ) -> ActionPlan:
        if round_number == 1 or not completed_steps:
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(
                        action=ActionType.CLICK,
                        x=500,
                        y=500,
                        target_description="Chat message input box (mock)",
                        reasoning="Focus the chat input box first.",
                        confidence=0.95,
                    ),
                    ActionCommand(
                        action=ActionType.TYPE,
                        text="Navneet Krishnan",
                        target_description="Focused chat message input box (mock)",
                        reasoning="Type the requested name after focusing the input box.",
                        confidence=0.95,
                    ),
                ],
            )
        reason = failure_context.validation.reason if failure_context else "retry"
        return ActionPlan(
            overall_goal=f"Remaining steps after: {reason}",
            steps=[
                ActionCommand(
                    action=ActionType.TYPE,
                    text="Navneet Krishnan",
                    target_description="Focused chat message input box (mock retry)",
                    reasoning="Retry typing the requested name from the failed step.",
                    confidence=0.95,
                ),
            ],
        )

    def validate_action(
        self,
        before: Screenshot,  # noqa: ARG002
        after: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        action: ActionCommand,
        *,
        step_number: int = 1,  # noqa: ARG002
        total_steps: int = 1,  # noqa: ARG002
    ) -> ValidationResult:
        self.validate_calls += 1
        # Simulate failure on step 2 (the TYPE step) when fail_first_validation is enabled
        if self.fail_first_validation and self.validate_calls == 2:
            return ValidationResult(
                success=False,
                reason="Mock validation simulated text not appearing on the first type attempt.",
                suggestion="Re-type 'Navneet Krishnan' into the focused input field.",
            )
        return ValidationResult(
            success=True,
            reason=f"Mock validation confirmed subtask '{action.action.value}' succeeded.",
        )

    def check_goal_complete(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult:
        has_click = any(s.action == ActionType.CLICK for s in completed_steps)
        has_type = any(s.action == ActionType.TYPE for s in completed_steps)
        if has_click and has_type:
            return GoalCheckResult(
                complete=True,
                reason="Mock goal check confirmed both click and type subtasks finished.",
            )
        return GoalCheckResult(
            complete=False,
            reason="Mock goal check found remaining subtasks.",
            remaining_work="Finish typing 'Navneet Krishnan'.",
        )
