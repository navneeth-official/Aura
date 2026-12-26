"""Google AI Studio (Gemini API) wrapper for transcription, planning, and validation."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Protocol, Type, TypeVar

from pydantic import BaseModel

from aura.config import AuraConfig
from aura.schemas import ActionCommand, ActionType, ValidationResult
from aura.screen import Screenshot

T = TypeVar("T", bound=BaseModel)

PLANNER_SYSTEM_PROMPT = """You are Aura, a precise single-screen desktop automation planner.
You are given:
1. A screenshot of the user's current screen.
2. A single, simple voice command transcribed to text.
3. Optional feedback if a previous attempt did not pass visual validation.

Your job is to output ONE structured JSON action command that directly executes the user's request on the current screen.

Rules:
- Use normalized coordinates in the 0..1000 range for x and y:
  - x = 0 is the left edge, x = 1000 is the right edge.
  - y = 0 is the top edge, y = 1000 is the bottom edge.
- Target the visual center of the clickable button, icon, link, tab, or input field.
- Pick the simplest single action: move, click, double_click, right_click, type, press, hotkey, scroll, or wait.
- If the screenshot ALREADY clearly satisfies the user's request, return action="done".
- If the requested item is completely absent or cannot be acted on from this screen alone, return action="cannot_complete" and explain why in reasoning.
- If previous attempt feedback is provided, adjust your target coordinates or action type accordingly instead of blindly repeating a failed action.
"""

VALIDATOR_SYSTEM_PROMPT = """You are Aura's post-action visual verifier.
You are given:
1. The user's original command.
2. The JSON action that was executed.
3. The BEFORE screenshot (prior to the action).
4. The AFTER screenshot (captured shortly after the action).

Decide whether the user's requested action succeeded by comparing the BEFORE and AFTER screenshots.

Rules:
- Set success=true ONLY when there is clear visual evidence of change or fulfillment comparing BEFORE and AFTER (for example: menu opened, button highlighted/toggled, app/window focused, label changed, input filled, page scrolled).
- For click, double_click, right_click, type, press, hotkey, and scroll actions: if BEFORE and AFTER are pixel-identical or show no visible change, you MUST set success=false (do NOT assume the action worked just because the target exists).
- Never invent or hallucinate state changes that are not visible in the AFTER screenshot.
- Set success=false if nothing meaningfully changed, the wrong element was clicked, or the task is still incomplete.
- When success=false, provide a concrete, short suggestion in `suggestion` explaining what the next attempt should adjust (e.g. coordinates too high, try double_click instead of click, click input box first).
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


class AuraBrain(Protocol):
    """Interface implemented by GeminiClient and MockGeminiClient."""

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str: ...

    def plan_action(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        attempt: int = 1,
        previous_action: ActionCommand | None = None,
        previous_validation: ValidationResult | None = None,
    ) -> ActionCommand: ...

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
    ) -> ValidationResult: ...


class GeminiClient:
    """Calls Google AI Studio free-tier models via the official google-genai SDK."""

    def __init__(self, config: AuraConfig) -> None:
        from google import genai

        self.config = config
        self._transcribe_client = genai.Client(
            api_key=config.transcribe_api_key,
            http_options={"api_version": "v1beta"},
        )
        self._vision_client = genai.Client(api_key=config.vision_api_key)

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
                transcript = (interaction.output_text or "").strip()
            finally:
                tmp_path.unlink(missing_ok=True)
                if uploaded_name:
                    try:
                        self._transcribe_client.files.delete(name=uploaded_name)
                    except Exception:
                        pass

            if not transcript:
                raise RuntimeError("Transcription returned empty text.")
            return transcript

        # Multimodal fallback (e.g., gemini-3.5-flash-lite or gemini-3.8-flash)
        from google.genai import types

        response = self._transcribe_client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                (
                    "Transcribe the spoken desktop command verbatim, removing only filler words "
                    "(like 'um' or 'uh'). Return ONLY the plain command text with no quotes or preamble."
                ),
            ],
        )
        transcript = (response.text or "").strip()
        if not transcript:
            raise RuntimeError("Transcription returned empty text.")
        return transcript

    def plan_action(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        attempt: int = 1,
        previous_action: ActionCommand | None = None,
        previous_validation: ValidationResult | None = None,
    ) -> ActionCommand:
        """Ask Gemini to produce the execution command JSON for the current screenshot."""
        from google.genai import types

        prompt_parts = [
            f"User command: {command}",
            f"Attempt: {attempt}",
            f"Screenshot pixel size (reference only, still output 0..1000 normalized coords): {screenshot.width}x{screenshot.height}",
        ]
        if previous_action is not None:
            prompt_parts.append(f"Previous action JSON:\n{previous_action.model_dump_json(indent=2)}")
        if previous_validation is not None:
            prompt_parts.append(
                f"Previous validation failed: {previous_validation.reason}\n"
                f"Suggestion: {previous_validation.suggestion or 'Try a more accurate target/action.'}"
            )

        response = self._vision_client.models.generate_content(
            model=self.config.vision_model,
            contents=[
                types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                "\n\n".join(prompt_parts),
            ],
            config=self._build_json_config(
                self.config.vision_model,
                ActionCommand,
                PLANNER_SYSTEM_PROMPT,
            ),
        )
        return self._parse_structured(response.text, ActionCommand)

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
    ) -> ValidationResult:
        """Ask Gemini to compare before/after screenshots and verify task completion."""
        from google.genai import types

        unchanged_note = (
            "Pixel diff check: BEFORE and AFTER screenshots are BYTE-IDENTICAL (no pixels changed)."
            if before.png_bytes == after.png_bytes
            else "Pixel diff check: BEFORE and AFTER screenshots differ."
        )

        response = self._vision_client.models.generate_content(
            model=self.config.validation_model,
            contents=[
                f"User command: {command}",
                f"Executed action JSON:\n{action.model_dump_json(indent=2)}",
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


class MockGeminiClient:
    """Deterministic fake client for testing the end-to-end pipeline without API keys."""

    def __init__(self, *, fail_first_validation: bool = False) -> None:
        self.fail_first_validation = fail_first_validation
        self.validate_calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:  # noqa: ARG002
        return "Click the center button"

    def plan_action(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
        *,
        attempt: int = 1,
        previous_action: ActionCommand | None = None,  # noqa: ARG002
        previous_validation: ValidationResult | None = None,  # noqa: ARG002
    ) -> ActionCommand:
        return ActionCommand(
            action=ActionType.CLICK,
            x=500,
            y=500 if attempt == 1 else 510,
            target_description="Center target button (mock)",
            reasoning=f"Mock action for command '{command}' (attempt {attempt})",
            confidence=0.95,
        )

    def validate_action(
        self,
        before: Screenshot,  # noqa: ARG002
        after: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        action: ActionCommand,  # noqa: ARG002
    ) -> ValidationResult:
        self.validate_calls += 1
        if self.fail_first_validation and self.validate_calls == 1:
            return ValidationResult(
                success=False,
                reason="Mock validation simulated a missed click on attempt 1.",
                suggestion="Shift Y slightly lower to y=510.",
            )
        return ValidationResult(
            success=True,
            reason="Mock validation confirmed the target button responded.",
        )
