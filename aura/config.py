"""Runtime configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AuraConfig:
    gemini_api_key: str
    transcribe_api_key: str
    vision_api_key: str
    transcribe_model: str = "gemini-transcribe-1"
    vision_model: str = "gemini-3.5-flash-lite"
    validation_model: str = "gemini-3.5-flash-lite"
    max_retries: int = 3
    action_settle_seconds: float = 0.8
    mouse_move_duration: float = 0.25
    sample_rate: int = 16000
    runs_dir: Path = Path("runs")
    dry_run: bool = False
    save_artifacts: bool = True

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        require_api_key: bool = True,
        max_retries: int | None = None,
        dry_run: bool = False,
        save_artifacts: bool = True,
        runs_dir: Path | None = None,
    ) -> "AuraConfig":
        load_dotenv(dotenv_path=env_file, override=False)

        base_key = os.getenv("GEMINI_API_KEY", "").strip()
        transcribe_key = os.getenv("GEMINI_TRANSCRIBE_API_KEY", "").strip() or base_key
        vision_key = os.getenv("GEMINI_VISION_API_KEY", "").strip() or base_key

        if require_api_key and (not transcribe_key or not vision_key):
            raise ValueError(
                "Missing Gemini API key. Copy .env.example to .env and set GEMINI_API_KEY "
                "(or GEMINI_TRANSCRIBE_API_KEY / GEMINI_VISION_API_KEY)."
            )

        vision_model = os.getenv("VISION_MODEL", "gemini-3.5-flash-lite").strip()
        validation_model = os.getenv("VALIDATION_MODEL", "").strip() or vision_model
        transcribe_model = os.getenv("TRANSCRIBE_MODEL", "gemini-transcribe-1").strip()

        retries = max_retries if max_retries is not None else int(os.getenv("MAX_RETRIES", "3"))
        if retries < 1:
            raise ValueError("max_retries must be >= 1")

        return cls(
            gemini_api_key=base_key,
            transcribe_api_key=transcribe_key,
            vision_api_key=vision_key,
            transcribe_model=transcribe_model,
            vision_model=vision_model,
            validation_model=validation_model,
            max_retries=retries,
            action_settle_seconds=float(os.getenv("ACTION_SETTLE_SECONDS", "0.8")),
            mouse_move_duration=float(os.getenv("MOUSE_MOVE_DURATION", "0.25")),
            sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
            runs_dir=runs_dir or Path(os.getenv("RUNS_DIR", "runs")),
            dry_run=dry_run,
            save_artifacts=save_artifacts,
        )
