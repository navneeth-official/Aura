from __future__ import annotations

import pytest
from pydantic import ValidationError

from aura.audio import detect_audio_mime_type
from aura.schemas import ActionCommand, ActionPlan, ActionType, ValidationResult, normalized_to_pixels


def test_normalized_to_pixels_corners_and_center():
    assert normalized_to_pixels(0, 0, 1920, 1080) == (0, 0)
    assert normalized_to_pixels(1000, 1000, 1920, 1080) == (1919, 1079)
    assert normalized_to_pixels(500, 500, 1920, 1080) == (960, 540)


def test_normalized_to_pixels_raw_mode_and_clamping():
    assert normalized_to_pixels(2500, -10, 1920, 1080, coordinate_space="pixels") == (1919, 0)
    assert normalized_to_pixels(300, 400, 1280, 720, coordinate_space="pixels") == (300, 400)


def test_normalized_to_pixels_invalid_screen_size():
    with pytest.raises(ValueError):
        normalized_to_pixels(500, 500, 0, 1080)


def test_action_command_json_round_trip():
    cmd = ActionCommand(
        action=ActionType.DOUBLE_CLICK,
        x=420,
        y=680,
        target_description="Notes desktop icon",
        reasoning="Double-clicking the Notes icon opens it.",
        confidence=0.92,
    )
    payload = cmd.model_dump_json()
    restored = ActionCommand.model_validate_json(payload)
    assert restored == cmd


def test_action_command_rejects_out_of_range_normalized_coords():
    with pytest.raises(ValidationError):
        ActionCommand(
            action=ActionType.CLICK,
            x=1200,
            y=500,
            target_description="Invalid",
            reasoning="Out of bounds",
        )


def test_validation_result_schema():
    res = ValidationResult(
        success=False,
        reason="The menu did not open.",
        suggestion="Click slightly lower.",
    )
    assert not res.success
    assert res.suggestion == "Click slightly lower."


def test_detect_audio_mime_type():
    assert detect_audio_mime_type("cmd.wav") == "audio/wav"
    assert detect_audio_mime_type("cmd.MP3") == "audio/mp3"
    assert detect_audio_mime_type("voice.m4a") == "audio/m4a"
    assert detect_audio_mime_type("clip.unknownext") == "audio/wav"


def test_action_plan_json_round_trip():
    plan = ActionPlan(
        overall_goal="Write Navneet Krishnan in chat and send",
        steps=[
            ActionCommand(
                action=ActionType.CLICK,
                x=600,
                y=900,
                target_description="Chat input",
                reasoning="Focus input",
            ),
            ActionCommand(
                action=ActionType.TYPE,
                text="Navneet Krishnan",
                target_description="Chat input",
                reasoning="Type name",
            ),
            ActionCommand(
                action=ActionType.PRESS,
                key="enter",
                target_description="Chat input",
                reasoning="Send",
            ),
        ],
    )
    restored = ActionPlan.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert len(restored.steps) == 3

