"""Skydive-inspired floating desktop HUD application for Aura.

Design principles (UI setup only; keeps Aura's own sequential Gemini backend intact):
- Borderless, always-on-top translucent pill anchored at top-center (draggable anywhere).
- Breathing animated Aura Orb showing state: Sleeping / Listening / Thinking / Working / Done / Stopped / Error.
- Wakes immediately on launch to execute your first sequence, then sleeps until you say "Hey Aura"
  (or click the Orb / press Cmd+D to type).
- Same-panel Speak <-> Type toggle (Cmd+D / Ctrl+D), Stop button + double-Esc stop (2x within 1s).
- Collapsible compact Task Queue & Activity drawer (hidden by default).
- Compact Settings sheet (Wake Word, Mouse Speed, Vision Model, Max Retries, Hide HUD during captures, Clear History).
- Automatically hides the HUD while taking screenshots so Gemini never sees Aura's own UI.
"""

from __future__ import annotations

import argparse
import math
import queue
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageTk

from aura.audio import record_audio, record_chunk, record_until_silence
from aura.config import AuraConfig
from aura.events import (
    AuraStatus,
    AuraUIEvent,
    DoubleEscapeDetector,
    TrackProgressItem,
    duration_for_mouse_speed,
    speed_label_for_duration,
)
from aura.executor import ActionExecutor
from aura.gemini_client import GeminiClient, MockGeminiClient
from aura.parallel_executor import ParallelExecutor
from aura.screen import Screenshot, capture_screenshot, make_placeholder_screenshot
from aura.session import run_voice_session

# Dark glass palette inspired by Skydive's floating macOS pill
BG_PILL = "#10141C"
BG_SURFACE = "#171D28"
BG_INPUT = "#0C0F16"
BORDER_COLOR = "#283244"
TEXT_PRIMARY = "#F3F6FA"
TEXT_MUTED = "#8E9AAF"
TEXT_DIM = "#606B7E"
ACCENT_BLUE = "#38BDF8"
ACCENT_INDIGO = "#6366F1"
ACCENT_GREEN = "#34D399"
ACCENT_AMBER = "#FBBF24"
ACCENT_RED = "#F87171"

ORB_PALETTES: dict[AuraStatus, tuple[str, str, str]] = {
    "sleeping": ("#4F46E5", "#1E2438", "#7C86B8"),
    "listening": ("#22D3EE", "#2563EB", "#A5F3FC"),
    "thinking": ("#A78BFA", "#4F46E5", "#DDD6FE"),
    "working": ("#38BDF8", "#F59E0B", "#E0F2FE"),
    "done": ("#34D399", "#059669", "#D1FAE5"),
    "stopped": ("#FBBF24", "#D97706", "#FEF3C7"),
    "error": ("#F87171", "#DC2626", "#FEE2E2"),
}


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def render_orb_frame(
    size: int,
    status: AuraStatus,
    phase: float,
    *,
    bg_hex: str = BG_PILL,
) -> Image.Image:
    """Render a crisp 4x supersampled glowing Aura Orb icon frame."""
    scale = 4
    s = size * scale
    cx = cy = s // 2
    bg_rgb = _hex_to_rgb(bg_hex)
    c1_hex, c2_hex, hi_hex = ORB_PALETTES.get(status, ORB_PALETTES["sleeping"])
    c1 = _hex_to_rgb(c1_hex)
    c2 = _hex_to_rgb(c2_hex)
    hi = _hex_to_rgb(hi_hex)

    img = Image.new("RGB", (s, s), bg_rgb)
    draw = ImageDraw.Draw(img)

    pulse = 0.5 + 0.5 * math.sin(phase)
    if status == "sleeping":
        radius_frac = 0.25 + 0.025 * pulse
        glow_strength = 0.22 + 0.12 * pulse
    elif status == "listening":
        radius_frac = 0.29 + 0.055 * pulse
        glow_strength = 0.42 + 0.22 * pulse
    elif status in ("thinking", "working"):
        radius_frac = 0.28 + 0.03 * pulse
        glow_strength = 0.38 + 0.18 * pulse
    else:
        radius_frac = 0.28 + 0.02 * pulse
        glow_strength = 0.35 + 0.12 * pulse

    # Soft radial outer glow
    max_glow = int(s * 0.48)
    core_r = int(s * radius_frac)
    for step in range(8, 0, -1):
        frac = step / 8.0
        r = int(core_r + (max_glow - core_r) * frac)
        alpha = glow_strength * ((1.0 - frac) ** 1.7)
        col = _blend(bg_rgb, _blend(c1, c2, 0.35), alpha)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)

    # Gradient sphere core
    for step in range(12, 0, -1):
        frac = step / 12.0
        r = max(1, int(core_r * frac))
        offset = int((1.0 - frac) * core_r * 0.22)
        col = _blend(hi, _blend(c1, c2, frac * 0.85), frac)
        draw.ellipse(
            (cx - r - offset, cy - r - offset, cx + r - offset, cy + r - offset),
            fill=col,
        )

    # Crisp orbiting ring while thinking/working
    if status in ("thinking", "working"):
        ring_r = int(s * 0.38)
        deg = (phase * 75.0) % 360.0
        ring_w = max(2, int(2.2 * scale))
        draw.arc(
            (cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r),
            start=deg,
            end=deg + 115,
            fill=_blend(c1, hi, 0.65),
            width=ring_w,
        )
        draw.arc(
            (cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r),
            start=deg + 180,
            end=deg + 245,
            fill=_blend(c2, hi, 0.3),
            width=max(1, ring_w - 2),
        )

    # Mini animated waveform bars inside core when listening
    if status == "listening":
        bar_w = max(2, int(2.0 * scale))
        gap = int(3.2 * scale)
        for i in range(-1, 2):
            h = int((0.06 + 0.08 * abs(math.sin(phase * 1.9 + i * 1.1))) * s)
            bx = cx + i * (bar_w + gap)
            draw.rounded_rectangle(
                (bx - bar_w // 2, cy - h, bx + bar_w // 2, cy + h),
                radius=bar_w // 2,
                fill=(255, 255, 255),
            )

    # Crisp checkmark when done
    if status == "done":
        w = max(2, int(2.6 * scale))
        p1 = (cx - int(s * 0.11), cy + int(s * 0.01))
        p2 = (cx - int(s * 0.02), cy + int(s * 0.10))
        p3 = (cx + int(s * 0.12), cy - int(s * 0.08))
        draw.line([p1, p2, p3], fill=(255, 255, 255), width=w, joint="curve")

    return img.resize((size, size), Image.Resampling.LANCZOS)


def _update_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update selected keys in a local .env file while preserving comments and API keys."""
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
                continue
        new_lines.append(line)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        for key, val in remaining.items():
            new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


class AuraHUDApp:
    """Floating Skydive-style top-center pill HUD hosting Aura's live session backend."""

    PILL_WIDTH = 476
    ORB_SIZE = 44

    def __init__(
        self,
        config: AuraConfig,
        *,
        use_mock: bool = False,
        env_path: Path | None = None,
        demo_state: AuraStatus | None = None,
        auto_start_session: bool = True,
    ) -> None:
        self.config = config
        self.use_mock = use_mock
        self.env_path = env_path or Path(".env")
        self.auto_start_session = auto_start_session

        self.root = tk.Tk()
        self.root.title("Aura")
        self.root.overrideredirect(True)
        self.root.configure(bg=BORDER_COLOR)
        try:
            self.root.attributes("-topmost", True)
        except tk.TclError:
            pass
        try:
            self.root.attributes("-alpha", 0.96)
        except tk.TclError:
            pass

        # Thread-safe communication with the background voice/agent worker
        self.ui_queue: queue.Queue[AuraUIEvent] = queue.Queue()
        self.text_command_queue: queue.Queue[str] = queue.Queue()
        self.cancel_event = threading.Event()
        self.manual_wake_event = threading.Event()
        self.exit_event = threading.Event()
        self.esc_detector = DoubleEscapeDetector(window_seconds=1.0)

        # Current UI state
        self.status: AuraStatus = demo_state or "listening"
        self.headline: str = "Listening..." if self.status == "listening" else "Say 'Hey Aura'"
        self.detail: str = "Speak your command or press Cmd+D to type"
        self.transcript: str = ""
        self.tracks: list[TrackProgressItem] = []
        self.recent_logs: list[str] = []
        self.type_mode: bool = False
        self.drawer_open: bool = False
        self.settings_win: tk.Toplevel | None = None
        self._phase: float = 0.0
        self._orb_photo: ImageTk.PhotoImage | None = None
        self._drag_offset = (0, 0)
        self._worker_thread: threading.Thread | None = None
        self._hidden_for_capture = threading.Event()

        self._build_ui()
        self._place_top_center()
        self._bind_shortcuts()

        if demo_state is not None:
            self._apply_demo_state(demo_state)

        # Start animation + event polling loop
        self.root.after(40, self._tick)

        if self.auto_start_session and demo_state is None:
            self._start_worker()

    def _build_ui(self) -> None:
        # 1px subtle border wrapper (gives a clean glass edge on all platforms)
        self.outer = tk.Frame(self.root, bg=BORDER_COLOR, bd=0, padx=1, pady=1)
        self.outer.pack(fill="both", expand=True)

        self.card = tk.Frame(self.outer, bg=BG_PILL, bd=0)
        self.card.pack(fill="both", expand=True)

        # --- Primary compact pill row ---
        self.pill_row = tk.Frame(self.card, bg=BG_PILL, padx=12, pady=9)
        self.pill_row.pack(fill="x")

        self.orb_label = tk.Label(self.pill_row, bg=BG_PILL, cursor="hand2", bd=0)
        self.orb_label.pack(side="left", padx=(0, 10))
        self.orb_label.bind("<Button-1>", self._on_orb_click)

        # Status text stack (also serves as the main drag handle)
        self.text_frame = tk.Frame(self.pill_row, bg=BG_PILL, cursor="fleur")
        self.text_frame.pack(side="left", fill="x", expand=True)

        self.headline_var = tk.StringVar(value=self.headline)
        self.detail_var = tk.StringVar(value=self.detail)

        self.headline_lbl = tk.Label(
            self.text_frame,
            textvariable=self.headline_var,
            bg=BG_PILL,
            fg=TEXT_PRIMARY,
            font=("Helvetica", 12, "bold"),
            anchor="w",
            cursor="fleur",
        )
        self.headline_lbl.pack(fill="x")

        self.detail_lbl = tk.Label(
            self.text_frame,
            textvariable=self.detail_var,
            bg=BG_PILL,
            fg=TEXT_MUTED,
            font=("Helvetica", 9),
            anchor="w",
            cursor="fleur",
        )
        self.detail_lbl.pack(fill="x", pady=(1, 0))

        for widget in (self.pill_row, self.text_frame, self.headline_lbl, self.detail_lbl):
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_motion)

        # Compact right-side controls (strictly relevant to Aura)
        controls = tk.Frame(self.pill_row, bg=BG_PILL)
        controls.pack(side="right", padx=(8, 0))

        self.type_btn = self._icon_button(controls, "⌨", "Type / Voice (Cmd+D)", self.toggle_type_mode)
        self.type_btn.pack(side="left", padx=2)

        self.drawer_btn = self._icon_button(controls, "▾", "Toggle Tasks & Activity", self.toggle_drawer)
        self.drawer_btn.pack(side="left", padx=2)

        self.stop_btn = self._icon_button(
            controls,
            "■",
            "Stop (Esc ×2)",
            self.request_stop,
            fg=ACCENT_AMBER,
        )
        self.stop_btn.pack(side="left", padx=2)

        self.settings_btn = self._icon_button(controls, "⚙", "Settings", self.open_settings)
        self.settings_btn.pack(side="left", padx=2)

        self.quit_btn = self._icon_button(controls, "✕", "Quit Aura", self.quit_app, fg=TEXT_DIM)
        self.quit_btn.pack(side="left", padx=(2, 0))

        # --- Optional inline Type bar (Cmd+D / keyboard toggle, matching Skydive) ---
        self.type_frame = tk.Frame(self.card, bg=BG_SURFACE, padx=12, pady=8)
        entry_wrap = tk.Frame(self.type_frame, bg=BG_INPUT, highlightbackground=BORDER_COLOR, highlightthickness=1)
        entry_wrap.pack(side="left", fill="x", expand=True)

        self.cmd_entry = tk.Entry(
            entry_wrap,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_BLUE,
            relief="flat",
            bd=0,
            font=("Helvetica", 11),
        )
        self.cmd_entry.pack(fill="x", padx=8, pady=5)
        self.cmd_entry.bind("<Return>", self._submit_typed_command)

        self.run_btn = tk.Button(
            self.type_frame,
            text="Run",
            command=self._submit_typed_command,
            bg=ACCENT_INDIGO,
            fg="#FFFFFF",
            activebackground="#4F46E5",
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=12,
            pady=4,
            font=("Helvetica", 10, "bold"),
            cursor="hand2",
        )
        self.run_btn.pack(side="left", padx=(8, 0))

        # --- Optional collapsible Tasks & Activity Drawer ---
        self.drawer_frame = tk.Frame(self.card, bg=BG_SURFACE, padx=12, pady=10)

        self.drawer_transcript_lbl = tk.Label(
            self.drawer_frame,
            text="No command yet.",
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            font=("Helvetica", 9, "italic"),
            anchor="w",
            justify="left",
            wraplength=self.PILL_WIDTH - 32,
        )
        self.drawer_transcript_lbl.pack(fill="x", pady=(0, 6))

        tk.Frame(self.drawer_frame, bg=BORDER_COLOR, height=1).pack(fill="x", pady=(0, 6))

        self.tracks_container = tk.Frame(self.drawer_frame, bg=BG_SURFACE)
        self.tracks_container.pack(fill="x", pady=(0, 6))

        self.log_lbl = tk.Label(
            self.drawer_frame,
            text="",
            bg=BG_INPUT,
            fg=TEXT_MUTED,
            font=("Courier", 9),
            anchor="nw",
            justify="left",
            padx=8,
            pady=6,
            wraplength=self.PILL_WIDTH - 48,
        )
        self.log_lbl.pack(fill="x")

        hint_lbl = tk.Label(
            self.drawer_frame,
            text="Tip: Esc ×2 stops current task · Say 'Hey Aura' to wake · Say 'Quit Aura' to exit",
            bg=BG_SURFACE,
            fg=TEXT_DIM,
            font=("Helvetica", 8),
            anchor="w",
        )
        hint_lbl.pack(fill="x", pady=(6, 0))

    def _icon_button(
        self,
        parent: tk.Widget,
        symbol: str,
        tooltip: str,
        command: Callable[[], None],
        *,
        fg: str = TEXT_MUTED,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=symbol,
            command=command,
            bg=BG_PILL,
            fg=fg,
            activebackground=BG_SURFACE,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            width=2,
            font=("Helvetica", 11),
            cursor="hand2",
            highlightthickness=0,
        )
        # Subtle status hint on hover
        btn.bind("<Enter>", lambda _e, t=tooltip: self.detail_var.set(t))
        btn.bind("<Leave>", lambda _e: self.detail_var.set(self.detail))
        return btn

    def _place_top_center(self) -> None:
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        x = max(12, (sw - self.PILL_WIDTH) // 2)
        y = 36 if sys.platform == "darwin" else 20
        self.root.geometry(f"{self.PILL_WIDTH}x64+{x}+{y}")
        self._resize_to_content()

    def _resize_to_content(self) -> None:
        self.root.update_idletasks()
        req_h = max(62, self.outer.winfo_reqheight())
        x = self.root.winfo_x()
        y = self.root.winfo_y()
        self.root.geometry(f"{self.PILL_WIDTH}x{req_h}+{x}+{y}")

    def _bind_shortcuts(self) -> None:
        self.root.bind_all("<Escape>", self._on_escape)
        self.root.bind_all("<Command-d>", lambda _e: self.toggle_type_mode())
        self.root.bind_all("<Control-d>", lambda _e: self.toggle_type_mode())

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag_motion(self, event: tk.Event) -> None:
        nx = event.x_root - self._drag_offset[0]
        ny = event.y_root - self._drag_offset[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _on_orb_click(self, _event: tk.Event) -> None:
        if self.status in ("sleeping", "done", "stopped", "error"):
            self.manual_wake_event.set()
            self._push_log("Waking Aura...")
        elif self.status in ("working", "thinking"):
            self.toggle_drawer()

    def _on_escape(self, _event: tk.Event) -> None:
        if self.esc_detector.register_press():
            self.request_stop()

    def toggle_type_mode(self) -> None:
        self.type_mode = not self.type_mode
        if self.type_mode:
            self.type_frame.pack(fill="x", after=self.pill_row)
            self.cmd_entry.focus_set()
        else:
            self.type_frame.pack_forget()
        self._resize_to_content()

    def toggle_drawer(self) -> None:
        self.drawer_open = not self.drawer_open
        if self.drawer_open:
            self.drawer_frame.pack(fill="x")
            self.drawer_btn.configure(text="▴")
            self._refresh_drawer()
        else:
            self.drawer_frame.pack_forget()
            self.drawer_btn.configure(text="▾")
        self._resize_to_content()

    def _submit_typed_command(self, _event: tk.Event | None = None) -> None:
        text = self.cmd_entry.get().strip()
        if not text:
            return
        self.cmd_entry.delete(0, "end")
        self.text_command_queue.put(text)
        self._push_log(f"Queued: {text}")
        if self.status == "sleeping":
            self.headline = "Starting..."
            self.detail = text[:72]
            self.headline_var.set(self.headline)
            self.detail_var.set(self.detail)

    def request_stop(self) -> None:
        self.cancel_event.set()
        self.headline = "Stopping..."
        self.detail = "Finishing current step safely"
        self.headline_var.set(self.headline)
        self.detail_var.set(self.detail)
        self._push_log("Stop requested (Esc ×2 / Stop button).")

    def quit_app(self) -> None:
        self.cancel_event.set()
        self.exit_event.set()
        self.root.destroy()

    def _push_log(self, line: str) -> None:
        self.recent_logs.append(line)
        self.recent_logs = self.recent_logs[-6:]
        if self.drawer_open:
            self._refresh_drawer()

    def _refresh_drawer(self) -> None:
        if self.transcript:
            shown = self.transcript if len(self.transcript) <= 150 else self.transcript[:147] + "..."
            self.drawer_transcript_lbl.configure(text=f"“{shown}”")
        else:
            self.drawer_transcript_lbl.configure(text="No command yet.")

        for child in self.tracks_container.winfo_children():
            child.destroy()

        badge_map = {
            "done": ("✓", ACCENT_GREEN),
            "active": ("●", ACCENT_BLUE),
            "failed": ("✕", ACCENT_RED),
            "pending": ("○", TEXT_DIM),
        }
        for idx, item in enumerate(self.tracks, start=1):
            sym, color = badge_map.get(item.status, ("○", TEXT_DIM))
            row = tk.Frame(self.tracks_container, bg=BG_SURFACE)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=sym, bg=BG_SURFACE, fg=color, font=("Helvetica", 10, "bold"), width=2).pack(side="left")
            tk.Label(
                row,
                text=f"{idx}. {item.name}",
                bg=BG_SURFACE,
                fg=TEXT_PRIMARY if item.status == "active" else TEXT_MUTED,
                font=("Helvetica", 9, "bold" if item.status == "active" else "normal"),
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

        self.log_lbl.configure(text="\n".join(self.recent_logs) if self.recent_logs else "Ready.")
        self._resize_to_content()

    def _apply_event(self, ev: AuraUIEvent) -> None:
        self.status = ev.status
        if ev.headline:
            self.headline = ev.headline
            self.headline_var.set(self.headline)
        if ev.detail:
            self.detail = ev.detail
            self.detail_var.set(self.detail)
        if ev.transcript is not None:
            self.transcript = ev.transcript
        if ev.tracks:
            self.tracks = list(ev.tracks)
        if ev.log_line:
            self._push_log(ev.log_line)
        if self.drawer_open:
            self._refresh_drawer()

    def _apply_demo_state(self, state: AuraStatus) -> None:
        if state == "sleeping":
            self._apply_event(
                AuraUIEvent(
                    status="sleeping",
                    headline="Say 'Hey Aura'",
                    detail="Sleeping · click orb or press Cmd+D to type",
                    log_line="Sleeping. Listening quietly for 'Hey Aura'.",
                )
            )
        elif state == "working":
            self._apply_event(
                AuraUIEvent(
                    status="working",
                    headline="Task 2/4 · Apple TV",
                    detail="click · Play button for first movie",
                    transcript="Play the 3rd song in Music, open Apple TV and play a movie, open Photos, then write a note.",
                    tracks=[
                        TrackProgressItem("track_1", "Music", "done"),
                        TrackProgressItem("track_2", "Apple TV", "active"),
                        TrackProgressItem("track_3", "Photos", "pending"),
                        TrackProgressItem("track_4", "Notes", "pending"),
                    ],
                    log_line="[Apple TV] click · Play button for first movie",
                )
            )
            self.toggle_drawer()
        elif state == "done":
            self._apply_event(
                AuraUIEvent(
                    status="done",
                    headline="Done",
                    detail="Completed all 3/3 sequential tasks · tiling windows",
                )
            )
        else:
            self._apply_event(
                AuraUIEvent(
                    status="listening",
                    headline="Listening...",
                    detail="Speak your command or press Cmd+D to type",
                    log_line="Aura woke up and is listening.",
                )
            )

    def _tick(self) -> None:
        # Drain pending events pushed by background worker thread
        while True:
            try:
                ev = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_event(ev)

        # Advance breathing orb animation
        speed = 0.08 if self.status == "sleeping" else 0.16 if self.status == "listening" else 0.22
        self._phase += speed
        frame = render_orb_frame(self.ORB_SIZE, self.status, self._phase, bg_hex=BG_PILL)
        self._orb_photo = ImageTk.PhotoImage(frame)
        self.orb_label.configure(image=self._orb_photo)

        self.root.after(45, self._tick)

    def _capture_without_hud(self, base_fn: Callable[[], Screenshot]) -> Screenshot:
        """Hide Aura's floating pill briefly while taking a model screenshot (like Skydive)."""
        if not self.config.hide_hud_during_capture or self.exit_event.is_set():
            return base_fn()

        done_hide = threading.Event()
        done_show = threading.Event()

        def _hide() -> None:
            try:
                self.root.withdraw()
            except Exception:
                pass
            done_hide.set()

        def _show() -> None:
            try:
                if not self.exit_event.is_set():
                    self.root.deiconify()
            except Exception:
                pass
            done_show.set()

        self.root.after(0, _hide)
        done_hide.wait(timeout=0.4)
        time.sleep(0.05)
        try:
            return base_fn()
        finally:
            self.root.after(0, _show)
            done_show.wait(timeout=0.4)

    def _start_worker(self) -> None:
        def _run() -> None:
            def _on_event(ev: AuraUIEvent) -> None:
                self.ui_queue.put(ev)

            if self.use_mock:
                brain = MockGeminiClient()
                base_shot = lambda: make_placeholder_screenshot(label="MOCK")  # noqa: E731
                rec_init = lambda: (b"mock", "audio/wav")  # noqa: E731
                rec_chunk = lambda: (time.sleep(0.5) or (b"", "audio/wav", 0.0))  # noqa: E731
                rec_cmd = lambda: (b"mock", "audio/wav")  # noqa: E731
            else:
                brain = GeminiClient(self.config)
                base_shot = capture_screenshot
                rec_init = lambda: record_audio(sample_rate=self.config.sample_rate)  # noqa: E731
                rec_chunk = lambda: record_chunk(  # noqa: E731
                    self.config.wake_chunk_seconds,
                    sample_rate=self.config.sample_rate,
                )
                rec_cmd = lambda: record_until_silence(  # noqa: E731
                    sample_rate=self.config.sample_rate,
                    silence_rms_threshold=self.config.silence_rms_threshold,
                    silence_duration=self.config.command_silence_seconds,
                    max_duration=self.config.command_max_seconds,
                )

            screenshot_fn = lambda: self._capture_without_hud(base_shot)  # noqa: E731
            executor = ActionExecutor(
                dry_run=self.config.dry_run,
                move_duration=self.config.mouse_move_duration,
            )
            runner = ParallelExecutor(
                config=self.config,
                brain=brain,
                executor=executor,
                screenshot_fn=screenshot_fn,
                cancel_event=self.cancel_event,
                on_event=_on_event,
            )
            run_voice_session(
                self.config,
                brain,
                runner,
                record_initial_fn=rec_init,
                record_chunk_fn=rec_chunk,
                record_command_fn=rec_cmd,
                on_event=_on_event,
                cancel_event=self.cancel_event,
                manual_wake_event=self.manual_wake_event,
                exit_event=self.exit_event,
                text_command_queue=self.text_command_queue,
            )
            if self.exit_event.is_set():
                return
            self.root.after(0, self.quit_app)

        self._worker_thread = threading.Thread(target=_run, daemon=True)
        self._worker_thread.start()

    def open_settings(self) -> None:
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.lift()
            return

        win = tk.Toplevel(self.root)
        self.settings_win = win
        win.title("Aura Settings")
        win.configure(bg=BG_SURFACE)
        win.geometry("360x360")
        win.resizable(False, False)
        try:
            win.attributes("-topmost", True)
        except tk.TclError:
            pass

        pad = {"padx": 16, "pady": (10, 0)}

        tk.Label(win, text="Aura Settings", bg=BG_SURFACE, fg=TEXT_PRIMARY, font=("Helvetica", 13, "bold"), anchor="w").pack(fill="x", padx=16, pady=(14, 4))

        # Wake word
        tk.Label(win, text="Wake phrase", bg=BG_SURFACE, fg=TEXT_MUTED, font=("Helvetica", 9), anchor="w").pack(fill="x", **pad)
        wake_var = tk.StringVar(value=self.config.wake_word)
        tk.Entry(win, textvariable=wake_var, bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=ACCENT_BLUE, relief="flat", font=("Helvetica", 10)).pack(fill="x", padx=16, pady=(2, 0), ipady=4)

        # Mouse speed (Deliberate / Balanced / Fast, matching Skydive's speed selector)
        tk.Label(win, text="Mouse speed", bg=BG_SURFACE, fg=TEXT_MUTED, font=("Helvetica", 9), anchor="w").pack(fill="x", **pad)
        speed_var = tk.StringVar(value=speed_label_for_duration(self.config.mouse_move_duration))
        speed_box = ttk.Combobox(win, textvariable=speed_var, values=("deliberate", "balanced", "fast"), state="readonly")
        speed_box.pack(fill="x", padx=16, pady=(2, 0))

        # Vision model
        tk.Label(win, text="Vision model", bg=BG_SURFACE, fg=TEXT_MUTED, font=("Helvetica", 9), anchor="w").pack(fill="x", **pad)
        model_var = tk.StringVar(value=self.config.vision_model)
        model_box = ttk.Combobox(
            win,
            textvariable=model_var,
            values=("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-helium"),
        )
        model_box.pack(fill="x", padx=16, pady=(2, 0))

        # Max retries
        tk.Label(win, text="Max retries (0 = keep retrying until complete)", bg=BG_SURFACE, fg=TEXT_MUTED, font=("Helvetica", 9), anchor="w").pack(fill="x", **pad)
        retry_var = tk.StringVar(value=str(self.config.max_retries))
        tk.Entry(win, textvariable=retry_var, bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=ACCENT_BLUE, relief="flat", font=("Helvetica", 10)).pack(fill="x", padx=16, pady=(2, 0), ipady=4)

        # Hide HUD during screenshots
        hide_var = tk.BooleanVar(value=self.config.hide_hud_during_capture)
        tk.Checkbutton(
            win,
            text="Hide Aura HUD during screenshots",
            variable=hide_var,
            bg=BG_SURFACE,
            fg=TEXT_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_SURFACE,
            activeforeground=TEXT_PRIMARY,
            font=("Helvetica", 9),
        ).pack(anchor="w", padx=14, pady=(12, 0))

        btn_row = tk.Frame(win, bg=BG_SURFACE)
        btn_row.pack(fill="x", padx=16, pady=(18, 12))

        def _clear_history() -> None:
            ok = messagebox.askyesno(
                "Clear Aura History",
                "This deletes saved screenshots and run logs inside the local 'runs/' folder.\n\n"
                "Your API key and settings in .env are kept.",
                parent=win,
            )
            if not ok:
                return
            runs_dir = self.config.runs_dir
            if runs_dir.exists():
                shutil.rmtree(runs_dir, ignore_errors=True)
            self.recent_logs.clear()
            self.tracks.clear()
            self.transcript = ""
            if self.drawer_open:
                self._refresh_drawer()
            self._push_log("Cleared local runs/ history.")

        def _save() -> None:
            try:
                retries = max(0, int(retry_var.get().strip() or "0"))
            except ValueError:
                messagebox.showerror("Invalid value", "Max retries must be a whole number (0 or higher).", parent=win)
                return

            wake = wake_var.get().strip().lower() or "hey aura"
            speed = speed_var.get().strip().lower() or "balanced"
            move_dur = duration_for_mouse_speed(speed)
            model = model_var.get().strip() or self.config.vision_model
            hide_hud = bool(hide_var.get())

            try:
                _update_env_file(
                    self.env_path,
                    {
                        "WAKE_WORD": wake,
                        "MOUSE_MOVE_DURATION": str(move_dur),
                        "VISION_MODEL": model,
                        "MAX_RETRIES": str(retries),
                        "HIDE_HUD_DURING_CAPTURE": "true" if hide_hud else "false",
                    },
                )
            except OSError:
                pass

            self.config = AuraConfig(
                **{
                    **self.config.__dict__,
                    "wake_word": wake,
                    "mouse_move_duration": move_dur,
                    "vision_model": model,
                    "validation_model": model,
                    "max_retries": retries,
                    "hide_hud_during_capture": hide_hud,
                }
            )
            self._push_log(f"Saved settings (model={model}, wake='{wake}', speed={speed}).")
            win.destroy()

        tk.Button(
            btn_row,
            text="Clear History",
            command=_clear_history,
            bg=BG_INPUT,
            fg=ACCENT_RED,
            relief="flat",
            padx=10,
            pady=5,
            font=("Helvetica", 9),
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Save",
            command=_save,
            bg=ACCENT_INDIGO,
            fg="#FFFFFF",
            relief="flat",
            padx=16,
            pady=5,
            font=("Helvetica", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

    def run(self) -> int:
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.quit_app()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aura-app",
        description="Launch Aura as a floating Skydive-style desktop HUD application.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan/validate without moving mouse or pressing keys.")
    parser.add_argument("--mock", action="store_true", help="Run offline with mock Gemini responses.")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Directory for saved run artifacts.")
    parser.add_argument(
        "--demo-state",
        choices=("sleeping", "listening", "working", "done"),
        default=None,
        help="Open the HUD in a static preview state without starting the mic/session.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    use_mock = bool(args.mock)
    dry_run = bool(args.dry_run or use_mock)

    try:
        config = AuraConfig.from_env(
            require_api_key=not (use_mock or args.demo_state),
            dry_run=dry_run,
            runs_dir=args.runs_dir,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    app = AuraHUDApp(
        config,
        use_mock=use_mock,
        demo_state=args.demo_state,
        auto_start_session=(args.demo_state is None),
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
