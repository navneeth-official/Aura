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
    max_retries: int = 0
    action_settle_seconds: float = 0.8
    mouse_move_duration: float = 0.25
    sample_rate: int = 16000
    runs_dir: Path = Path("runs")
    dry_run: bool = False
    save_artifacts: bool = True
    # Execution mode: 'live' (default Gemini Live API WebSocket mode),
    # 'sequential' (REST screenshot loop — 1-line revert option), or 'parallel'.
    execution_mode: str = "live"
    max_ambiguity_retries: int = 3
    # Gemini Live API settings (used when execution_mode == 'live')
    live_model: str = "gemini-live-1"
    live_thinking_level: str = "MINIMAL"
    live_jpeg_quality: int = 78
    live_max_width: int = 1440
    live_max_actions: int = 120
    # Resilient API retry settings (api_max_retries=0 means retry indefinitely on 503/429/transient errors)
    api_max_retries: int = 0
    api_retry_base_seconds: float = 2.0
    api_retry_max_wait_seconds: float = 30.0
    api_concurrency_limit: int = 2
    # Window management (maximize active task window, minimize between tasks, tile all at end)
    auto_tile_windows: bool = True
    auto_maximize_active_window: bool = True
    auto_minimize_between_tasks: bool = True
    menu_bar_reserve_px: int = 28
    dock_reserve_px: int = 84
    window_gap_px: int = 8
    # Continuous voice session / wake-word settings
    wake_word: str = "aura"
    quit_phrase: str = "quit aura"
    wake_chunk_seconds: float = 3.0
    silence_rms_threshold: float = 300.0
    command_silence_seconds: float = 1.6
    command_max_seconds: float = 20.0

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = None,
        require_api_key: bool = True,
        max_retries: int | None = None,
        execution_mode: str | None = None,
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

        retries = max_retries if max_retries is not None else int(os.getenv("MAX_RETRIES", "0"))
        if retries < 0:
            raise ValueError("max_retries must be >= 0 (0 = retry indefinitely)")

        mode = (execution_mode or os.getenv("EXECUTION_MODE", "live")).strip().lower()
        if mode not in ("live", "sequential", "parallel"):
            raise ValueError(f"Invalid EXECUTION_MODE '{mode}'. Use 'live', 'sequential', or 'parallel'.")

        max_ambiguity_retries = max(0, int(os.getenv("MAX_AMBIGUITY_RETRIES", "3")))

        live_model = os.getenv("LIVE_MODEL", "gemini-live-1").strip() or "gemini-live-1"
        live_thinking_level = os.getenv("LIVE_THINKING_LEVEL", "MINIMAL").strip().upper() or "MINIMAL"
        if live_thinking_level not in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
            raise ValueError(
                f"Invalid LIVE_THINKING_LEVEL '{live_thinking_level}'. Use MINIMAL, LOW, MEDIUM, or HIGH."
            )
        live_jpeg_quality = max(30, min(95, int(os.getenv("LIVE_JPEG_QUALITY", "78"))))
        live_max_width = max(320, int(os.getenv("LIVE_MAX_WIDTH", "1440")))
        live_max_actions = max(5, int(os.getenv("LIVE_MAX_ACTIONS", "120")))

        api_max_retries = int(os.getenv("API_MAX_RETRIES", "0"))
        if api_max_retries < 0:
            raise ValueError("api_max_retries must be >= 0 (0 = retry indefinitely)")

        api_concurrency_limit = max(1, int(os.getenv("API_CONCURRENCY_LIMIT", "2")))

        def _env_bool(name: str, default: bool = True) -> bool:
            raw = os.getenv(name, "true" if default else "false").strip().lower()
            return raw not in ("0", "false", "no", "off")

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
            execution_mode=mode,
            max_ambiguity_retries=max_ambiguity_retries,
            live_model=live_model,
            live_thinking_level=live_thinking_level,
            live_jpeg_quality=live_jpeg_quality,
            live_max_width=live_max_width,
            live_max_actions=live_max_actions,
            api_max_retries=api_max_retries,
            api_retry_base_seconds=float(os.getenv("API_RETRY_BASE_SECONDS", "2.0")),
            api_retry_max_wait_seconds=float(os.getenv("API_RETRY_MAX_WAIT_SECONDS", "30.0")),
            api_concurrency_limit=api_concurrency_limit,
            auto_tile_windows=_env_bool("AUTO_TILE_WINDOWS", True),
            auto_maximize_active_window=_env_bool("AUTO_MAXIMIZE_ACTIVE_WINDOW", True),
            auto_minimize_between_tasks=_env_bool("AUTO_MINIMIZE_BETWEEN_TASKS", True),
            menu_bar_reserve_px=int(os.getenv("MENU_BAR_RESERVE_PX", "28")),
            dock_reserve_px=int(os.getenv("DOCK_RESERVE_PX", "84")),
            window_gap_px=int(os.getenv("WINDOW_GAP_PX", "8")),
            wake_word=os.getenv("WAKE_WORD", "aura").strip().lower(),
            quit_phrase=os.getenv("QUIT_PHRASE", "quit aura").strip().lower(),
            wake_chunk_seconds=float(os.getenv("WAKE_CHUNK_SECONDS", "3.0")),
            silence_rms_threshold=float(os.getenv("SILENCE_RMS_THRESHOLD", "300.0")),
            command_silence_seconds=float(os.getenv("COMMAND_SILENCE_SECONDS", "1.6")),
            command_max_seconds=float(os.getenv("COMMAND_MAX_SECONDS", "20.0")),
        )
