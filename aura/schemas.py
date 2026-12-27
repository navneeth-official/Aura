"""Structured JSON schemas shared between Gemini planning, execution, and validation."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    MOVE = "move"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    DRAG = "drag"
    TYPE = "type"
    PRESS = "press"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    WAIT = "wait"
    SPEAK = "speak"
    DONE = "done"
    CANNOT_COMPLETE = "cannot_complete"


class MouseButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class NormalizedBox(BaseModel):
    """Normalized 0..1000 screen region assigned to a parallel track so all windows fit visibly."""

    x1: int = Field(ge=0, le=1000)
    y1: int = Field(ge=0, le=1000)
    x2: int = Field(ge=0, le=1000)
    y2: int = Field(ge=0, le=1000)

    def describe(self) -> str:
        return f"x={self.x1}..{self.x2}, y={self.y1}..{self.y2}"


class ActionCommand(BaseModel):
    """Execution command JSON produced by the vision model for the current screenshot."""

    action: ActionType = Field(description="The single UI action to execute on the current screen.")
    x: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Start/target X coordinate normalized to 0..1000 (0=left edge, 1000=right edge). Required for pointer actions.",
    )
    y: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Start/target Y coordinate normalized to 0..1000 (0=top edge, 1000=bottom edge). Required for pointer actions.",
    )
    end_x: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Destination X coordinate normalized to 0..1000. Required when action is 'drag'.",
    )
    end_y: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Destination Y coordinate normalized to 0..1000. Required when action is 'drag'.",
    )
    drag_duration: Optional[float] = Field(
        default=None,
        ge=0.05,
        le=5.0,
        description="Duration in seconds for a 'drag' movement (default ~0.45s).",
    )
    button: MouseButton = Field(
        default=MouseButton.LEFT,
        description="Mouse button to use for click or drag actions.",
    )
    text: Optional[str] = Field(
        default=None,
        description="Text to type when action is 'type'.",
    )
    key: Optional[str] = Field(
        default=None,
        description="Single key name (e.g. 'enter', 'tab', 'escape') when action is 'press'.",
    )
    keys: Optional[list[str]] = Field(
        default=None,
        description="Key combination (e.g. ['ctrl', 'c'] or ['command', 'l']) when action is 'hotkey'.",
    )
    scroll_amount: Optional[int] = Field(
        default=None,
        description="Scroll clicks when action is 'scroll' (positive=up, negative=down).",
    )
    wait_seconds: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Seconds to pause when action is 'wait'.",
    )
    target_description: str = Field(
        description="Short human-readable description of the UI element being targeted."
    )
    reasoning: str = Field(
        description="Concise explanation of why this action fulfills the user's request."
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Model confidence in the selected action and coordinates.",
    )
    coordinate_space: Literal["normalized_1000", "pixels"] = Field(
        default="normalized_1000",
        description="Coordinate system for x and y.",
    )
    needs_fresh_screen: bool = Field(
        default=False,
        description=(
            "Set true when this subtask targets an element that is NOT visible on the current "
            "screenshot yet (for example, clicking a Chrome profile after opening Chrome from the dock). "
            "Leave x and y as null; Aura will capture a fresh screenshot and ground it after prior steps run."
        ),
    )
    failure_category: Optional[Literal["insufficient_info", "ambiguous_screenshot"]] = Field(
        default=None,
        description=(
            "Required when action='cannot_complete'. Use 'insufficient_info' if the user's request is missing "
            "necessary details, or 'ambiguous_screenshot' if the screen cannot be disambiguated even after exiting fullscreen."
        ),
    )


class ActionPlan(BaseModel):
    """Ordered list of atomic UI subtasks produced by the vision model (no step count limit)."""

    overall_goal: str = Field(
        description="Brief restatement of the user's complete request or remaining goal from the current screen."
    )
    steps: list[ActionCommand] = Field(
        description="Ordered sequence of atomic subtasks to execute one by one. Include every action needed (e.g. click then type then press) with no artificial limit on count."
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional brief note about sequencing or anything to watch for.",
    )


class ValidationResult(BaseModel):
    """Post-action verification JSON returned by the vision model."""

    success: bool = Field(
        description="True only if the after-screenshot clearly shows THIS specific subtask succeeded."
    )
    reason: str = Field(
        description="Concrete visual evidence comparing the before and after screenshots (ignoring terminal logs)."
    )
    suggestion: Optional[str] = Field(
        default=None,
        description="If success is False, actionable guidance for replanning from the failed subtask.",
    )
    observation: Optional[str] = Field(
        default=None,
        description=(
            "Optional concise note of concrete data/items seen in the AFTER screenshot that relate "
            "to the user's goal (e.g. game titles & prices under Rs 100, search results, error messages)."
        ),
    )


class GoalCheckResult(BaseModel):
    """Overall completion check run after all steps in a planning round succeed."""

    complete: bool = Field(
        description="True ONLY if EVERY part of the user's original command has been completed."
    )
    reason: str = Field(
        description="Brief factual explanation comparing the original command against completed steps and the current screenshot."
    )
    remaining_work: Optional[str] = Field(
        default=None,
        description="If complete is False, concisely describe every subtask still left to execute.",
    )


class FailureContext(BaseModel):
    """Context passed to the planner when replanning remaining subtasks after a step fails."""

    failed_step: ActionCommand
    validation: ValidationResult
    remaining_steps: list[ActionCommand] = Field(default_factory=list)


class ExecutionOutcome(BaseModel):
    """Result returned by the local action executor."""

    executed: bool
    dry_run: bool
    message: str
    pixel_x: Optional[int] = None
    pixel_y: Optional[int] = None


class AttemptRecord(BaseModel):
    """Full audit record for a single executed subtask within a planning round."""

    attempt: int
    round_number: int = 1
    step_number: int = 1
    total_steps_in_round: int = 1
    action: ActionCommand
    execution: ExecutionOutcome
    validation: Optional[ValidationResult] = None
    before_image: Optional[str] = None
    after_image: Optional[str] = None
    action_file: Optional[str] = None
    validation_file: Optional[str] = None


class TaskTrack(BaseModel):
    """A sequential lane of subtasks that can run concurrently with other independent tracks."""

    track_id: str = Field(
        description="Short unique identifier such as 'track_1', 'track_2'."
    )
    name: str = Field(
        description="Short human-readable label (e.g. 'Movie playback', 'Music app')."
    )
    goal: str = Field(
        description="The exact portion of the user's request that this sequential track must complete."
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Track IDs that must finish before this track starts. Leave empty if independent.",
    )
    reasoning: str = Field(
        description="Why this group of subtasks belongs together sequentially and whether it is independent."
    )


class TaskDecomposition(BaseModel):
    """Output of the context analyzer splitting a voice query into parallelizable tracks."""

    overall_goal: str = Field(
        description="Concise summary of the full user request."
    )
    tracks: list[TaskTrack] = Field(
        description=(
            "Ordered list of execution tracks. Use 1 track when all subtasks depend on each other; "
            "use 2 or more independent tracks when separate apps/workflows can overlap concurrently."
        )
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional brief note about dependencies or execution ordering.",
    )


class TrackSummary(BaseModel):
    """Execution summary for a single track within a parallel run."""

    track_id: str
    name: str
    goal: str
    success: bool
    completed_steps: list[ActionCommand] = Field(default_factory=list)
    attempts: list[AttemptRecord] = Field(default_factory=list)
    final_message: str
    run_dir: Optional[str] = None


class TrackGoalUpdate(BaseModel):
    """In-place modification to a pending task that has NOT started executing yet."""

    track_id: str = Field(description="ID of the pending track whose goal should be replaced.")
    new_goal: str = Field(description="Updated goal text replacing the original pending goal.")
    reasoning: str = Field(default="", description="Brief reason for replacing this pending track.")


class InterruptDecision(BaseModel):
    """Structured routing decision when the user speaks 'Hey Aura, ...' mid-execution."""

    reply_text: str = Field(
        description=(
            "Short, natural spoken acknowledgment (1 sentence) telling the user how Aura is adapting "
            "(e.g. 'Got it, I will switch the song now and then return to Photos.')."
        )
    )
    updated_tracks: list[TrackGoalUpdate] = Field(
        default_factory=list,
        description="Pending (not-yet-started) tracks whose goals should be modified in place.",
    )
    cancelled_track_ids: list[str] = Field(
        default_factory=list,
        description="Pending track IDs that should be dropped completely.",
    )
    preempt_tasks: list[TaskTrack] = Field(
        default_factory=list,
        description=(
            "Ordered list of urgent modification task(s) to push onto the execution stack and run "
            "IMMEDIATELY before resuming the interrupted task. Use this whenever a task already started "
            "(e.g. music already playing in the background) or the user requests new immediate action(s)."
        ),
    )
    resume_current: bool = Field(
        default=True,
        description="True to resume the currently interrupted task after preempt_tasks finish; False if it was cancelled/replaced.",
    )
    resume_goal_override: Optional[str] = Field(
        default=None,
        description="Optional replacement goal for the interrupted task when resuming it.",
    )
    stop_all: bool = Field(
        default=False,
        description=(
            "Set true when the user asks to STOP / CANCEL / ABORT execution (e.g. 'please stop', "
            "'just give me what you already saw', 'never mind'). Clears the entire stack and stops immediately."
        ),
    )
    spoken_answer: Optional[str] = Field(
        default=None,
        description=(
            "Optional spoken answer to read aloud immediately (for example, summarizing the observed items "
            "when the user says 'stop and tell me what you already found')."
        ),
    )


class ThoughtDecision(BaseModel):
    """Strategic reasoning output before execution or when a loop/stall is detected mid-execution."""

    feasible: bool = Field(
        description=(
            "True if the request can be completed practically and token-efficiently with a clear UI strategy. "
            "False if it requires brute-force scrolling/scanning thousands of items, missing permissions, or isn't possible as phrased."
        )
    )
    action: Literal["proceed", "ask_user", "stop_and_report", "switch_strategy"] = Field(
        description=(
            "'proceed' to execute the efficient strategy, "
            "'ask_user' to ask a clarifying question or confirm a smarter alternative before acting, "
            "'switch_strategy' to pivot immediately to a better approach (mid-execution), "
            "or 'stop_and_report' to halt and explain/read out what was found."
        )
    )
    strategy_summary: str = Field(
        description="Brief lowest-token execution plan (prefer search, filters, categories, or direct URLs over scrolling)."
    )
    spoken_message: str = Field(
        description=(
            "Concise natural message (1-2 sentences) to speak aloud and show on the desktop subtitle: "
            "explain feasibility limits, propose a smarter approach, ask the user a question, or report findings."
        )
    )
    question_for_user: Optional[str] = Field(
        default=None,
        description="Specific question or confirmation prompt when action='ask_user'.",
    )
    refined_goal: Optional[str] = Field(
        default=None,
        description="Optional cleaner, more efficient goal text to execute instead of the raw request.",
    )
    needs_confirmation: bool = Field(
        default=False,
        description="True when Aura suggests a different approach and wants the user's yes/no before proceeding.",
    )


class PostExecutionReflection(BaseModel):
    """Concise coaching note produced after execution to help the user get faster/better results next time."""

    summary_note: str = Field(
        default="",
        description=(
            "Optional 1-sentence practical tip for future requests (e.g. a faster filter, Chrome URL, "
            "or clearer phrasing). Leave empty string if the execution was already optimal."
        ),
    )


class RunSummary(BaseModel):
    """Summary persisted for an end-to-end Aura voice command run."""

    transcript: str
    success: bool
    interrupted: bool = False
    completed_steps: list[ActionCommand] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    reflection: Optional[str] = None
    plan_files: list[str] = Field(default_factory=list)
    attempts: list[AttemptRecord] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)
    decomposition_file: Optional[str] = None
    global_goal_check_file: Optional[str] = None
    final_message: str
    run_dir: Optional[str] = None


def normalized_to_pixels(
    x: int,
    y: int,
    screen_width: int,
    screen_height: int,
    *,
    coordinate_space: Literal["normalized_1000", "pixels"] = "normalized_1000",
) -> tuple[int, int]:
    """Convert normalized [0..1000] (or raw pixel) coordinates into clamped screen pixels."""
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError(f"Invalid screen dimensions: {screen_width}x{screen_height}")

    if coordinate_space == "pixels":
        px, py = x, y
    else:
        px = round((x / 1000.0) * (screen_width - 1))
        py = round((y / 1000.0) * (screen_height - 1))

    clamped_x = max(0, min(screen_width - 1, px))
    clamped_y = max(0, min(screen_height - 1, py))
    return clamped_x, clamped_y
