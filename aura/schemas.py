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
    TYPE = "type"
    PRESS = "press"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    WAIT = "wait"
    DONE = "done"
    CANNOT_COMPLETE = "cannot_complete"


class MouseButton(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"


class ActionCommand(BaseModel):
    """Execution command JSON produced by the vision model for the current screenshot."""

    action: ActionType = Field(description="The single UI action to execute on the current screen.")
    x: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Target X coordinate normalized to 0..1000 (0=left edge, 1000=right edge). Required for pointer actions.",
    )
    y: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Target Y coordinate normalized to 0..1000 (0=top edge, 1000=bottom edge). Required for pointer actions.",
    )
    button: MouseButton = Field(
        default=MouseButton.LEFT,
        description="Mouse button to use for click actions.",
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


class ValidationResult(BaseModel):
    """Post-action verification JSON returned by the vision model."""

    success: bool = Field(
        description="True only if the after-screenshot clearly shows the user's requested task succeeded."
    )
    reason: str = Field(
        description="Concrete visual evidence comparing the before and after screenshots."
    )
    suggestion: Optional[str] = Field(
        default=None,
        description="If success is False, actionable guidance for the next attempt (e.g. slightly lower, double-click instead, focus input first).",
    )


class ExecutionOutcome(BaseModel):
    """Result returned by the local action executor."""

    executed: bool
    dry_run: bool
    message: str
    pixel_x: Optional[int] = None
    pixel_y: Optional[int] = None


class AttemptRecord(BaseModel):
    """Full audit record for a single ii -> iii -> iv cycle."""

    attempt: int
    action: ActionCommand
    execution: ExecutionOutcome
    validation: Optional[ValidationResult] = None
    before_image: Optional[str] = None
    after_image: Optional[str] = None
    action_file: Optional[str] = None
    validation_file: Optional[str] = None


class RunSummary(BaseModel):
    """Summary persisted for an end-to-end Aura voice command run."""

    transcript: str
    success: bool
    attempts: list[AttemptRecord]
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
