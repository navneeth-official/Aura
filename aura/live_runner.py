"""Gemini Live API (gemini-live-1) real-time desktop agent with function calling and timing metrics."""

from __future__ import annotations

import asyncio
import random
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from aura.agent import _should_tile_after
from aura.config import AuraConfig
from aura.executor import ActionExecutor
from aura.gemini_client import AuraBrain, is_transient_api_error
from aura.schemas import (
    ActionCommand,
    ActionType,
    AttemptRecord,
    ExecutionOutcome,
    MouseButton,
    RunSummary,
    TrackSummary,
)
from aura.screen import Screenshot, capture_screenshot, screenshot_to_jpeg
from aura.window_manager import (
    maximize_frontmost_window,
    minimize_all_windows,
    restore_and_tile_windows,
)

LIVE_SYSTEM_PROMPT = """You are Aura, a fast real-time desktop automation agent connected via Gemini Live.
You receive:
- A live view of the user's screen (JPEG frames sent at startup and immediately after every action).
- A spoken/transcribed user command that may contain ONE or MULTIPLE sequential app tasks.

Rules:
1. EXECUTE VIA TOOLS ONLY — do NOT give long spoken replies. Immediately call the next tool.
2. STRICT SEQUENTIAL SINGLE-APP EXECUTION:
   - Complete ONE app/task 100% before starting the next. Never jump between apps mid-task.
   - Aura automatically expands the active app window when launched. Do NOT manually resize/tile main windows.
   - When the current app/task is FULLY finished and visually verified in the latest screen frame, call `complete_current_task(task_name, summary)`. Aura will automatically minimize/hide that app so the next task starts on a clean desktop.
   - Do NOT manually press `command+h` or `command+m` to hide/background an app — `complete_current_task` handles that automatically!
   - When ALL requested tasks are finished, call `finish_all_tasks(summary)`. Aura will automatically restore and tile all task windows side-by-side so the user can review everything at once.
   - Ignore meta-clauses like "put/keep that in the background" or "show all applications in the window so they fit correctly" as separate tasks.
3. VERIFY EVERY ACTION USING THE FRESH SCREEN FRAME + `screen_changed`:
   - Every tool response includes `screen_changed` (true/false) and a fresh post-action screen frame.
   - Ignore Aura's own Terminal log window and bare Dock hover tooltips when judging success.
   - If `screen_changed` is false after a click/double_click/type/press/scroll, the action did NOT take effect! Do NOT assume it succeeded and do NOT repeat the exact same coordinates — adjust coordinates, click directly inside the target field first, or try a different control.
   - After any `desktop_scroll`, look at the NEW scrolled frame before deciding where to click.
4. COORDINATES & INPUT:
   - All pointer coordinates (`x`, `y`, `end_x`, `end_y`) are normalized `0..1000` (x: 0=left, 1000=right; y: 0=top, 1000=bottom).
   - Target the exact visual center of buttons, icons, tabs, and input fields.
   - Always click inside a text input field (e.g. search bar, Mail `To`/`Subject`, Notes body) before calling `desktop_type` — do not assume a hotkey like `command+n` focused the right field.
   - Keep each text string as ONE atomic `desktop_type` call (never split a name/sentence across multiple calls).
   - To dismiss an unwanted right-click menu, Dock menu, or modal popup, use `desktop_press(key="escape")`.
   - If a floating popup/dialog (e.g. Mail Compose) appears clipped offscreen, use `desktop_drag` on its visible titlebar to bring it inside screen bounds.
5. IMPLICIT MEDIA PLAYBACK & PAID-STORE SAFETY:
   - In Music, Apple TV, or video/audio apps, when asked to click/select/open a song or movie (and NOT told "don't play" / "just view details"), DO NOT stop on its album/movie detail page — click the visible **Play / Resume / Watch** button (or `desktop_double_click` the track row) so playback ACTUALLY starts!
   - Do NOT blindly use `desktop_press(key="return")` to play media unless a track row is visibly selected.
   - In Apple TV / stores, prefer **Library** / owned / playable items with a Play/Watch button. Avoid **Buy**, **Rent**, price tags (`₹`, `$`), **Subscribe**, and **Try It Free**. Never buy, rent, install, or subscribe (especially when asked "don't install").
   - If a movie opens a paid Buy/Rent/Subscribe modal, press `escape` / Back once and choose one playable free/owned item — or play its **Trailer / Preview** instead of looping endlessly across paid genres!
6. PRECISE ORDINAL (Nth ITEM) COUNTING:
   - Count carefully in reading order (top-to-bottom for lists/sidebars; left-to-right then top-to-bottom for grids).
   - In Apple Music, distinguish top nav (`Home`, `New`, `Radio`) from `Library` (`Recently Added`, `Artists`, `Albums`, `Songs`, ...) and `Playlists` / `Pins`.
   - If asked for the Nth song *"if that exists"* and fewer than N songs exist, play the last available song rather than clicking empty space.
7. DO NOT GIVE UP EARLY:
   - Only call `report_blocked` for genuine `insufficient_info` (missing essential user input like who to email) or unrecoverable `ambiguous_screenshot`.
   - If an app is still loading after launch, call `desktop_wait(seconds=2.0)` and check the fresh frame.
"""


def build_live_tools() -> list[dict[str, Any]]:
    """Function declarations exposed to gemini-live-1 over the WebSocket session."""
    return [
        {
            "function_declarations": [
                {
                    "name": "desktop_click",
                    "description": "Left-click (or right/middle-click) at normalized 0..1000 screen coordinates.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "INTEGER", "description": "0=left edge, 1000=right edge."},
                            "y": {"type": "INTEGER", "description": "0=top edge, 1000=bottom edge."},
                            "target": {"type": "STRING", "description": "Short description of the UI element clicked."},
                            "button": {"type": "STRING", "description": "Mouse button: 'left', 'right', or 'middle'. Defaults to 'left'."},
                        },
                        "required": ["x", "y", "target"],
                    },
                },
                {
                    "name": "desktop_double_click",
                    "description": "Double-click at normalized 0..1000 screen coordinates (e.g. files, songs, videos).",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "INTEGER"},
                            "y": {"type": "INTEGER"},
                            "target": {"type": "STRING"},
                        },
                        "required": ["x", "y", "target"],
                    },
                },
                {
                    "name": "desktop_right_click",
                    "description": "Right-click at normalized 0..1000 screen coordinates.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "INTEGER"},
                            "y": {"type": "INTEGER"},
                            "target": {"type": "STRING"},
                        },
                        "required": ["x", "y", "target"],
                    },
                },
                {
                    "name": "desktop_drag",
                    "description": "Drag mouse from (x, y) to (end_x, end_y) in normalized 0..1000 coordinates.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "INTEGER"},
                            "y": {"type": "INTEGER"},
                            "end_x": {"type": "INTEGER"},
                            "end_y": {"type": "INTEGER"},
                            "target": {"type": "STRING"},
                        },
                        "required": ["x", "y", "end_x", "end_y", "target"],
                    },
                },
                {
                    "name": "desktop_type",
                    "description": "Type the complete text string into the currently focused input field in one atomic call.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "text": {"type": "STRING", "description": "Exact text to type."},
                            "target": {"type": "STRING", "description": "Input field expected to receive the text."},
                        },
                        "required": ["text", "target"],
                    },
                },
                {
                    "name": "desktop_press",
                    "description": "Press a single keyboard key such as 'enter', 'tab', 'escape', 'space', 'backspace'.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "key": {"type": "STRING"},
                            "target": {"type": "STRING"},
                        },
                        "required": ["key", "target"],
                    },
                },
                {
                    "name": "desktop_hotkey",
                    "description": "Press a keyboard shortcut combination, e.g. ['command', 'space'], ['command', 'n'], ['ctrl', 'command', 'f'].",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "keys": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Modifier(s) and key in order.",
                            },
                            "target": {"type": "STRING"},
                        },
                        "required": ["keys", "target"],
                    },
                },
                {
                    "name": "desktop_scroll",
                    "description": "Scroll vertically at (x, y). Negative amount scrolls down; positive scrolls up.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "x": {"type": "INTEGER"},
                            "y": {"type": "INTEGER"},
                            "amount": {"type": "INTEGER", "description": "e.g. -5 down, +5 up."},
                            "target": {"type": "STRING"},
                        },
                        "required": ["x", "y", "amount", "target"],
                    },
                },
                {
                    "name": "desktop_wait",
                    "description": "Wait briefly for an app launch, loading spinner, or animation, then inspect the updated screen.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "seconds": {"type": "NUMBER", "description": "Wait duration between 0.5 and 5.0 seconds."},
                            "reason": {"type": "STRING"},
                        },
                        "required": ["seconds", "reason"],
                    },
                },
                {
                    "name": "complete_current_task",
                    "description": (
                        "Call ONLY when the current app/task is 100% completed and visually confirmed on screen. "
                        "Aura automatically minimizes/hides the app right after this call so the next task starts clean."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "task_name": {"type": "STRING", "description": "Short label (e.g. 'Music app')."},
                            "summary": {"type": "STRING", "description": "What was completed and visually confirmed."},
                        },
                        "required": ["task_name", "summary"],
                    },
                },
                {
                    "name": "finish_all_tasks",
                    "description": (
                        "Call ONLY after EVERY single task requested by the user is completely done. "
                        "Aura restores all touched app windows and tiles them side-by-side for visual review."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "summary": {"type": "STRING", "description": "Concise summary of all completed tasks."},
                        },
                        "required": ["summary"],
                    },
                },
                {
                    "name": "report_blocked",
                    "description": "Call ONLY if the task genuinely cannot continue due to missing user info or unrecoverable ambiguity.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "category": {
                                "type": "STRING",
                                "description": "'insufficient_info' or 'ambiguous_screenshot'.",
                            },
                            "reason": {"type": "STRING"},
                        },
                        "required": ["category", "reason"],
                    },
                },
            ]
        }
    ]


def _clamp_norm(val: Any) -> int:
    try:
        return max(0, min(1000, int(round(float(val)))))
    except (TypeError, ValueError):
        return 0


def tool_call_to_command(name: str, args: dict[str, Any]) -> ActionCommand | None:
    """Convert a Gemini Live function call into Aura's typed ActionCommand."""
    target = str(args.get("target") or args.get("reason") or name)
    if name == "desktop_click":
        btn_raw = str(args.get("button", "left")).strip().lower()
        btn = MouseButton(btn_raw) if btn_raw in ("left", "right", "middle") else MouseButton.LEFT
        return ActionCommand(
            action=ActionType.CLICK,
            x=_clamp_norm(args.get("x")),
            y=_clamp_norm(args.get("y")),
            button=btn,
            target_description=target,
            reasoning=f"Live click -> {target}",
        )
    if name == "desktop_double_click":
        return ActionCommand(
            action=ActionType.DOUBLE_CLICK,
            x=_clamp_norm(args.get("x")),
            y=_clamp_norm(args.get("y")),
            target_description=target,
            reasoning=f"Live double_click -> {target}",
        )
    if name == "desktop_right_click":
        return ActionCommand(
            action=ActionType.RIGHT_CLICK,
            x=_clamp_norm(args.get("x")),
            y=_clamp_norm(args.get("y")),
            button=MouseButton.RIGHT,
            target_description=target,
            reasoning=f"Live right_click -> {target}",
        )
    if name == "desktop_drag":
        return ActionCommand(
            action=ActionType.DRAG,
            x=_clamp_norm(args.get("x")),
            y=_clamp_norm(args.get("y")),
            end_x=_clamp_norm(args.get("end_x")),
            end_y=_clamp_norm(args.get("end_y")),
            target_description=target,
            reasoning=f"Live drag -> {target}",
        )
    if name == "desktop_type":
        return ActionCommand(
            action=ActionType.TYPE,
            text=str(args.get("text", "")),
            target_description=target,
            reasoning=f"Live type -> {target}",
        )
    if name == "desktop_press":
        return ActionCommand(
            action=ActionType.PRESS,
            key=str(args.get("key", "")).strip(),
            target_description=target,
            reasoning=f"Live press -> {target}",
        )
    if name == "desktop_hotkey":
        raw_keys = args.get("keys") or []
        keys = [str(k).strip() for k in raw_keys if str(k).strip()]
        return ActionCommand(
            action=ActionType.HOTKEY,
            keys=keys,
            target_description=target,
            reasoning=f"Live hotkey -> {keys}",
        )
    if name == "desktop_scroll":
        try:
            amount = int(round(float(args.get("amount", -5))))
        except (TypeError, ValueError):
            amount = -5
        return ActionCommand(
            action=ActionType.SCROLL,
            x=_clamp_norm(args.get("x", 500)),
            y=_clamp_norm(args.get("y", 500)),
            scroll_amount=amount,
            target_description=target,
            reasoning=f"Live scroll {amount} -> {target}",
        )
    if name == "desktop_wait":
        try:
            secs = max(0.2, min(5.0, float(args.get("seconds", 1.5))))
        except (TypeError, ValueError):
            secs = 1.5
        return ActionCommand(
            action=ActionType.WAIT,
            wait_seconds=secs,
            target_description=target,
            reasoning=f"Live wait {secs:.1f}s -> {target}",
        )
    return None


def _make_default_session_factory(config: AuraConfig):
    """Build an async context manager connecting to gemini-live-1 via google-genai."""

    @asynccontextmanager
    async def _connect() -> AsyncIterator[Any]:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=config.vision_api_key,
            http_options={"api_version": "v1beta"},
        )
        live_config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=LIVE_SYSTEM_PROMPT)]
            ),
            tools=build_live_tools(),
            thinking_config=types.ThinkingConfig(thinking_level=config.live_thinking_level),
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()
            ),
        )
        async with client.aio.live.connect(model=config.live_model, config=live_config) as session:
            yield session

    return _connect


def _wrap_blob(jpeg_bytes: bytes) -> Any:
    try:
        from google.genai import types

        return types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
    except ImportError:
        return {"data": jpeg_bytes, "mime_type": "image/jpeg"}


def _wrap_user_content(text: str) -> Any:
    try:
        from google.genai import types

        return types.Content(role="user", parts=[types.Part.from_text(text=text)])
    except ImportError:
        return {"role": "user", "parts": [{"text": text}]}


def _wrap_tool_response(call_id: str | None, name: str, payload: dict[str, Any]) -> Any:
    try:
        from google.genai import types

        return types.FunctionResponse(id=call_id, name=name, response=payload)
    except ImportError:
        return {"id": call_id, "name": name, "response": payload}


class LiveRunner:
    """Runs Aura tasks directly inside a persistent Gemini Live API WebSocket session."""

    def __init__(
        self,
        config: AuraConfig,
        brain: AuraBrain | None = None,
        executor: ActionExecutor | None = None,
        screenshot_fn: Callable[[], Screenshot] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        maximize_window_fn: Callable[[str], int] | None = None,
        minimize_windows_fn: Callable[[str], list[str]] | None = None,
        restore_and_tile_fn: Callable[[list[str], str], int] | None = None,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self.brain = brain
        self.executor = executor or ActionExecutor(
            dry_run=config.dry_run,
            move_duration=config.mouse_move_duration,
        )
        self.screenshot_fn = screenshot_fn or capture_screenshot
        self.sleep_fn = sleep_fn
        self.maximize_window_fn = maximize_window_fn or (
            lambda reason="": maximize_frontmost_window(config, reason=reason)
        )
        self.minimize_windows_fn = minimize_windows_fn or (
            lambda reason="": minimize_all_windows(config, reason=reason)
        )
        self.restore_and_tile_fn = restore_and_tile_fn or (
            lambda apps, reason="": restore_and_tile_windows(config, apps or None, reason=reason)
        )
        self.session_factory = session_factory or _make_default_session_factory(config)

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

    def _encode_frame(self, shot: Screenshot) -> bytes:
        return screenshot_to_jpeg(
            shot,
            max_width=self.config.live_max_width,
            quality=self.config.live_jpeg_quality,
        )

    def run_from_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> RunSummary:
        """Transcribe voice command, then execute inside the persistent Live WebSocket session."""
        if self.brain is None:
            raise RuntimeError("Audio transcription requires a brain client.")
        print("[i] Transcribing voice command...")
        transcript = self.brain.transcribe_audio(audio_bytes, mime_type=mime_type)
        print(f"[i] Transcript: {transcript}")
        return self.run(transcript)

    def run(self, command: str) -> RunSummary:
        """Run the user command synchronously via an internal asyncio loop."""
        command = command.strip()
        if not command:
            raise ValueError("Command text cannot be empty.")
        return asyncio.run(self._run_async(command))

    async def _run_async(self, command: str) -> RunSummary:
        run_start = time.monotonic()
        run_dir = self._create_run_dir()
        self._save_text(run_dir, "transcript.txt", command + "\n")

        # Clean desktop before starting so the first app opens without clutter
        self.minimize_windows_fn("initial clean desktop")

        completed_steps: list[ActionCommand] = []
        attempts: list[AttemptRecord] = []
        tracks: list[TrackSummary] = []
        touched_apps: list[str] = []
        seen_apps: set[str] = set()
        model_latencies: list[float] = []
        step_timings: list[dict[str, Any]] = []
        connect_seconds = 0.0

        current_task_steps: list[ActionCommand] = []
        current_task_attempts: list[AttemptRecord] = []
        task_start = time.monotonic()

        success = False
        final_message = ""
        reconnect_attempt = 0
        ambiguity_retries = 0
        global_action_idx = 0
        last_screen_bytes: bytes | None = None

        def _record_minimized(names: list[str]) -> None:
            for nm in names:
                if nm and nm not in seen_apps:
                    seen_apps.add(nm)
                    touched_apps.append(nm)

        def _finalize_task(task_name: str, summary_text: str, ok: bool) -> TrackSummary:
            nonlocal task_start, current_task_steps, current_task_attempts
            elapsed = round(time.monotonic() - task_start, 2)
            tid = f"task_{len(tracks) + 1}"
            ts = TrackSummary(
                track_id=tid,
                name=task_name,
                goal=task_name,
                success=ok,
                completed_steps=list(current_task_steps),
                attempts=list(current_task_attempts),
                elapsed_seconds=elapsed,
                final_message=summary_text,
            )
            tracks.append(ts)
            current_task_steps = []
            current_task_attempts = []
            task_start = time.monotonic()
            print(
                f"[live] Completed {tid} ({task_name}) in {elapsed:.2f}s "
                f"({len(ts.completed_steps)} step(s)): {summary_text}"
            )
            return ts

        print(
            f"[live] Starting Gemini Live session ({self.config.live_model}, "
            f"thinking={self.config.live_thinking_level})..."
        )

        while True:
            try:
                t_conn = time.monotonic()
                async with self.session_factory() as session:
                    conn_dt = time.monotonic() - t_conn
                    connect_seconds += conn_dt
                    print(f"[live] Connected in {conn_dt:.2f}s (WebSocket open).")

                    # Send initial (or post-reconnect) crisp JPEG frame + task goal
                    initial_shot = self.screenshot_fn()
                    last_screen_bytes = self._encode_frame(initial_shot)
                    await session.send_realtime_input(video=_wrap_blob(last_screen_bytes))

                    if not tracks and not completed_steps:
                        prompt_text = (
                            f"User request:\n{command}\n\n"
                            "Execute EVERY task strictly sequentially using tools. "
                            "After completing each app/task, call `complete_current_task` (Aura minimizes it automatically). "
                            "After ALL tasks are complete, call `finish_all_tasks` (Aura tiles all windows automatically)."
                        )
                    else:
                        done_list = ", ".join(t.name for t in tracks) or "none yet"
                        recent_steps = [
                            f"{s.action.value}->{s.target_description}" for s in completed_steps[-8:]
                        ]
                        prompt_text = (
                            f"Resuming after a temporary connection reset.\n"
                            f"Original user request:\n{command}\n\n"
                            f"Already completed tasks (DO NOT REPEAT): {done_list}\n"
                            f"Most recent actions executed: {', '.join(recent_steps) or 'none'}\n\n"
                            "Look at the fresh screen frame and continue strictly from where you left off."
                        )

                    t_wait_model = time.monotonic()
                    await session.send_client_content(
                        turns=_wrap_user_content(prompt_text),
                        turn_complete=True,
                    )

                    idle_nudges = 0
                    while global_action_idx < self.config.live_max_actions:
                        turn_had_tool = False
                        transcript_chunks: list[str] = []
                        saw_go_away = False

                        async for msg in session.receive():
                            if getattr(msg, "go_away", None) is not None:
                                saw_go_away = True

                            sc = getattr(msg, "server_content", None)
                            if sc is not None:
                                out_tx = getattr(sc, "output_transcription", None)
                                if out_tx is not None and getattr(out_tx, "text", None):
                                    transcript_chunks.append(out_tx.text)

                            tc = getattr(msg, "tool_call", None)
                            if tc is not None and getattr(tc, "function_calls", None):
                                turn_had_tool = True
                                idle_nudges = 0
                                for fc in tc.function_calls:
                                    model_dt = time.monotonic() - t_wait_model
                                    model_latencies.append(model_dt)
                                    fn_name = fc.name
                                    fn_args = dict(fc.args or {})
                                    fn_id = getattr(fc, "id", None)

                                    # Task boundary: minimize current app and continue cleanly to the next task
                                    if fn_name == "complete_current_task":
                                        task_name = str(fn_args.get("task_name") or f"Task {len(tracks) + 1}")
                                        summary_txt = str(fn_args.get("summary") or "Completed.")
                                        _finalize_task(task_name, summary_txt, ok=True)
                                        minimized = self.minimize_windows_fn(f"after {task_name}")
                                        _record_minimized(minimized)
                                        fresh_shot = self.screenshot_fn()
                                        last_screen_bytes = self._encode_frame(fresh_shot)
                                        await session.send_realtime_input(video=_wrap_blob(last_screen_bytes))
                                        t_wait_model = time.monotonic()
                                        await session.send_tool_response(
                                            function_responses=[
                                                _wrap_tool_response(
                                                    fn_id,
                                                    fn_name,
                                                    {
                                                        "status": "task_completed_and_minimized",
                                                        "minimized_apps": minimized,
                                                        "note": (
                                                            "Fresh desktop frame sent. Proceed strictly to the NEXT "
                                                            "remaining task, or call finish_all_tasks if all tasks are done."
                                                        ),
                                                    },
                                                )
                                            ]
                                        )
                                        continue

                                    # All tasks done: restore & tile all touched windows side-by-side
                                    if fn_name == "finish_all_tasks":
                                        summary_txt = str(fn_args.get("summary") or "All tasks completed.")
                                        if current_task_steps or not tracks:
                                            _finalize_task("Final task", summary_txt, ok=True)
                                            minimized = self.minimize_windows_fn("after final task")
                                            _record_minimized(minimized)
                                        print(
                                            f"\n[live] All tasks completed (model latency {model_dt:.2f}s)! "
                                            "Restoring and tiling all windows..."
                                        )
                                        self.restore_and_tile_fn(
                                            touched_apps,
                                            "final overview of all completed tasks",
                                        )
                                        await session.send_tool_response(
                                            function_responses=[
                                                _wrap_tool_response(
                                                    fn_id,
                                                    fn_name,
                                                    {"status": "done", "restored_apps": touched_apps},
                                                )
                                            ]
                                        )
                                        success = True
                                        final_message = summary_txt
                                        break

                                    if fn_name == "report_blocked":
                                        category = str(fn_args.get("category") or "ambiguous_screenshot")
                                        reason = str(fn_args.get("reason") or "Blocked.")
                                        if (
                                            category == "ambiguous_screenshot"
                                            and ambiguity_retries < self.config.max_ambiguity_retries
                                        ):
                                            ambiguity_retries += 1
                                            print(
                                                f"[live] Ambiguous screenshot ({ambiguity_retries}/"
                                                f"{self.config.max_ambiguity_retries}); refreshing view..."
                                            )
                                            self.maximize_window_fn("ambiguity retry")
                                            fresh_shot = self.screenshot_fn()
                                            last_screen_bytes = self._encode_frame(fresh_shot)
                                            await session.send_realtime_input(video=_wrap_blob(last_screen_bytes))
                                            t_wait_model = time.monotonic()
                                            await session.send_tool_response(
                                                function_responses=[
                                                    _wrap_tool_response(
                                                        fn_id,
                                                        fn_name,
                                                        {
                                                            "status": "retry_with_fresh_screen",
                                                            "note": "Refreshed full-size frame sent. Inspect carefully and continue.",
                                                        },
                                                    )
                                                ]
                                            )
                                            continue
                                        _finalize_task("Blocked task", f"{category}: {reason}", ok=False)
                                        success = False
                                        final_message = f"Cannot complete ({category}): {reason}"
                                        await session.send_tool_response(
                                            function_responses=[
                                                _wrap_tool_response(
                                                    fn_id,
                                                    fn_name,
                                                    {"status": "stopped", "category": category},
                                                )
                                            ]
                                        )
                                        break

                                    # Regular desktop action tool
                                    cmd = tool_call_to_command(fn_name, fn_args)
                                    if cmd is None:
                                        t_wait_model = time.monotonic()
                                        await session.send_tool_response(
                                            function_responses=[
                                                _wrap_tool_response(
                                                    fn_id,
                                                    fn_name,
                                                    {"status": "unknown_tool", "error": f"Unsupported tool {fn_name}"},
                                                )
                                            ]
                                        )
                                        continue

                                    global_action_idx += 1
                                    t_exec = time.monotonic()
                                    outcome: ExecutionOutcome = self.executor.execute(cmd)
                                    exec_dt = time.monotonic() - t_exec

                                    if not self.config.dry_run and self.config.action_settle_seconds > 0:
                                        self.sleep_fn(self.config.action_settle_seconds)

                                    if outcome.executed and _should_tile_after(cmd):
                                        if not self.config.dry_run:
                                            self.sleep_fn(0.6)
                                        self.maximize_window_fn(
                                            f"after {cmd.action.value}: {cmd.target_description}"
                                        )

                                    after_shot = self.screenshot_fn()
                                    after_jpeg = self._encode_frame(after_shot)
                                    screen_changed = (
                                        last_screen_bytes is None or after_jpeg != last_screen_bytes
                                    )
                                    last_screen_bytes = after_jpeg

                                    print(
                                        f"[live #{global_action_idx}] model={model_dt:.2f}s exec={exec_dt:.2f}s "
                                        f"changed={screen_changed} | {outcome.message}"
                                    )

                                    rec = AttemptRecord(
                                        attempt=global_action_idx,
                                        round_number=len(tracks) + 1,
                                        step_number=len(current_task_steps) + 1,
                                        total_steps_in_round=len(current_task_steps) + 1,
                                        action=cmd,
                                        execution=outcome,
                                    )
                                    attempts.append(rec)
                                    current_task_attempts.append(rec)
                                    completed_steps.append(cmd)
                                    current_task_steps.append(cmd)
                                    step_timings.append(
                                        {
                                            "step": global_action_idx,
                                            "action": cmd.action.value,
                                            "target": cmd.target_description,
                                            "model_latency_s": round(model_dt, 3),
                                            "exec_s": round(exec_dt, 3),
                                            "screen_changed": screen_changed,
                                        }
                                    )

                                    # Always push the fresh post-action screen BEFORE the tool response
                                    await session.send_realtime_input(video=_wrap_blob(after_jpeg))
                                    t_wait_model = time.monotonic()
                                    await session.send_tool_response(
                                        function_responses=[
                                            _wrap_tool_response(
                                                fn_id,
                                                fn_name,
                                                {
                                                    "status": "executed" if outcome.executed or outcome.dry_run else "skipped",
                                                    "message": outcome.message,
                                                    "screen_changed": screen_changed,
                                                    "hint": (
                                                        "Verify on the new frame and continue to the next action."
                                                        if screen_changed or cmd.action == ActionType.WAIT
                                                        else "NO PIXEL CHANGE detected! Adjust target/coordinates before retrying; do NOT assume this worked."
                                                    ),
                                                },
                                            )
                                        ]
                                    )

                                if final_message:
                                    break

                            if sc is not None and getattr(sc, "turn_complete", False):
                                break

                        if final_message:
                            break

                        if saw_go_away:
                            raise ConnectionError("Live API GoAway received — reconnecting cleanly.")

                        if transcript_chunks:
                            spoken = "".join(transcript_chunks).strip()
                            if spoken:
                                print(f"[live said] {spoken}")

                        if not turn_had_tool:
                            idle_nudges += 1
                            if idle_nudges > 2:
                                _finalize_task("Live session ended", "Model stopped issuing tool calls.", ok=False)
                                success = False
                                final_message = "Live session stopped before calling finish_all_tasks."
                                break
                            # Nudge model with fresh frame to keep calling tools until all tasks finish
                            fresh_shot = self.screenshot_fn()
                            last_screen_bytes = self._encode_frame(fresh_shot)
                            await session.send_realtime_input(video=_wrap_blob(last_screen_bytes))
                            t_wait_model = time.monotonic()
                            await session.send_client_content(
                                turns=_wrap_user_content(
                                    "Continue executing the remaining task(s) via tool calls. "
                                    "If the current app is done call `complete_current_task`; "
                                    "if ALL tasks are done call `finish_all_tasks`."
                                ),
                                turn_complete=True,
                            )

                    if not final_message and global_action_idx >= self.config.live_max_actions:
                        _finalize_task("Max actions reached", f"Reached LIVE_MAX_ACTIONS={self.config.live_max_actions}.", ok=False)
                        success = False
                        final_message = f"Stopped after reaching LIVE_MAX_ACTIONS={self.config.live_max_actions}."
                    break

            except Exception as exc:
                if not is_transient_api_error(exc):
                    raise
                reconnect_attempt += 1
                if self.config.api_max_retries > 0 and reconnect_attempt > self.config.api_max_retries:
                    raise
                exp = min(reconnect_attempt - 1, 6)
                base_wait = min(
                    self.config.api_retry_max_wait_seconds,
                    self.config.api_retry_base_seconds * (2**exp),
                )
                wait_seconds = min(
                    self.config.api_retry_max_wait_seconds,
                    base_wait + random.uniform(0.0, 1.0),
                )
                print(
                    f"[live] Temporary connection/API error (reconnect {reconnect_attempt}): "
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                )
                print(f"[live] Waiting {wait_seconds:.1f}s before reconnecting...")
                self.sleep_fn(wait_seconds)

        total_elapsed = round(time.monotonic() - run_start, 2)
        avg_latency = round(sum(model_latencies) / len(model_latencies), 3) if model_latencies else 0.0
        timing = {
            "mode": "live",
            "model": self.config.live_model,
            "thinking_level": self.config.live_thinking_level,
            "connect_seconds": round(connect_seconds, 3),
            "total_elapsed_seconds": total_elapsed,
            "avg_model_latency_seconds": avg_latency,
            "min_model_latency_seconds": round(min(model_latencies), 3) if model_latencies else 0.0,
            "max_model_latency_seconds": round(max(model_latencies), 3) if model_latencies else 0.0,
            "actions_executed": len(completed_steps),
            "tasks_completed": sum(1 for t in tracks if t.success),
            "reconnects": reconnect_attempt,
            "per_task": [
                {"task": t.track_id, "name": t.name, "elapsed_s": t.elapsed_seconds, "steps": len(t.completed_steps)}
                for t in tracks
            ],
            "per_step": step_timings,
        }

        summary = RunSummary(
            transcript=command,
            success=success,
            completed_steps=completed_steps,
            attempts=attempts,
            tracks=tracks,
            timing=timing,
            final_message=final_message,
            run_dir=str(run_dir) if run_dir is not None else None,
        )
        self._save_text(run_dir, "run_summary.json", summary.model_dump_json(indent=2) + "\n")
        return summary
