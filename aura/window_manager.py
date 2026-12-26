"""Window layout manager: exits fullscreen, tiles open apps above the Dock, and falls back to mouse drag."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from aura.config import AuraConfig
from aura.schemas import NormalizedBox


@dataclass(frozen=True)
class WindowBounds:
    """Rectangle coordinates in logical screen pixels."""

    x: int
    y: int
    width: int
    height: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


def compute_window_layout(
    num_windows: int,
    screen_width: int,
    screen_height: int,
    *,
    menu_bar_height: int = 28,
    dock_height: int = 84,
    gap: int = 8,
) -> list[WindowBounds]:
    """Compute non-overlapping side-by-side / grid rectangles leaving menu bar and Dock visible."""
    if num_windows <= 0:
        return []
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError(f"Invalid screen size: {screen_width}x{screen_height}")

    usable_x = gap
    usable_y = menu_bar_height + gap
    usable_w = max(200, screen_width - 2 * gap)
    usable_h = max(200, screen_height - menu_bar_height - dock_height - 2 * gap)

    if num_windows == 1:
        return [WindowBounds(x=usable_x, y=usable_y, width=usable_w, height=usable_h)]

    cols = math.ceil(math.sqrt(num_windows))
    rows = math.ceil(num_windows / cols)
    cell_h = max(120, (usable_h - (rows - 1) * gap) // rows)

    slots: list[WindowBounds] = []
    remaining = num_windows
    for row in range(rows):
        row_cols = min(cols, remaining)
        cell_w = max(160, (usable_w - (row_cols - 1) * gap) // row_cols)
        y = usable_y + row * (cell_h + gap)
        for col in range(row_cols):
            x = usable_x + col * (cell_w + gap)
            # Expand rightmost/bottommost slot slightly to absorb integer rounding remainder
            w = (usable_x + usable_w - x) if col == row_cols - 1 else cell_w
            h = (usable_y + usable_h - y) if row == rows - 1 else cell_h
            slots.append(WindowBounds(x=x, y=y, width=w, height=h))
        remaining -= row_cols

    return slots


def compute_normalized_zones(
    num_tracks: int,
    screen_width: int = 1440,
    screen_height: int = 900,
    *,
    menu_bar_height: int = 28,
    dock_height: int = 84,
    gap: int = 8,
) -> list[NormalizedBox]:
    """Compute normalized 0..1000 screen zones so each parallel track keeps its app visibly separated."""
    slots = compute_window_layout(
        num_tracks,
        screen_width,
        screen_height,
        menu_bar_height=menu_bar_height,
        dock_height=dock_height,
        gap=gap,
    )
    zones: list[NormalizedBox] = []
    for s in slots:
        x1 = max(0, min(1000, round((s.x / screen_width) * 1000)))
        y1 = max(0, min(1000, round((s.y / screen_height) * 1000)))
        x2 = max(0, min(1000, round(((s.x + s.width) / screen_width) * 1000)))
        y2 = max(0, min(1000, round(((s.y + s.height) / screen_height) * 1000)))
        zones.append(NormalizedBox(x1=x1, y1=y1, x2=x2, y2=y2))
    return zones


def bounds_match(actual: WindowBounds, target: WindowBounds, tolerance: int = 40) -> bool:
    """Return True if actual window bounds are close enough to the target tile slot."""
    return (
        abs(actual.x - target.x) <= tolerance
        and abs(actual.y - target.y) <= tolerance
        and abs(actual.width - target.width) <= tolerance
        and abs(actual.height - target.height) <= tolerance
    )


def _clamp_safe(x: int, y: int, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Clamp pixel coords safely inside screen edges and away from the (0, 0) failsafe corner."""
    cx = max(2, min(screen_w - 2, x))
    cy = max(2, min(screen_h - 2, y))
    if cx < 6 and cy < 6:
        cx, cy = 6, 6
    return cx, cy


def drag_window_to_bounds(
    current: WindowBounds,
    target: WindowBounds,
    screen_width: int,
    screen_height: int,
    *,
    gui_backend: Any | None = None,
    move_duration: float = 0.2,
    drag_duration: float = 0.35,
    sleep_fn=time.sleep,
) -> None:
    """Manually drag a window's titlebar to move it, then its bottom-right corner to resize it."""
    if gui_backend is None:
        import pyautogui

        pyautogui.FAILSAFE = True
        gui_backend = pyautogui

    # 1. Move window by grabbing center of titlebar (14px below top edge)
    title_start_x, title_start_y = _clamp_safe(
        current.x + current.width // 2,
        current.y + 14,
        screen_width,
        screen_height,
    )
    dx = target.x - current.x
    dy = target.y - current.y
    title_end_x, title_end_y = _clamp_safe(
        title_start_x + dx,
        title_start_y + dy,
        screen_width,
        screen_height,
    )

    if abs(dx) > 12 or abs(dy) > 12:
        gui_backend.moveTo(title_start_x, title_start_y, duration=move_duration)
        sleep_fn(0.05)
        gui_backend.mouseDown(x=title_start_x, y=title_start_y, button="left")
        sleep_fn(0.05)
        gui_backend.moveTo(title_end_x, title_end_y, duration=drag_duration)
        sleep_fn(0.05)
        gui_backend.mouseUp(x=title_end_x, y=title_end_y, button="left")
        sleep_fn(0.1)

    # 2. Resize window by grabbing its bottom-right corner after the move
    post_x = current.x + dx
    post_y = current.y + dy
    corner_start_x, corner_start_y = _clamp_safe(
        post_x + current.width - 3,
        post_y + current.height - 3,
        screen_width,
        screen_height,
    )
    corner_end_x, corner_end_y = _clamp_safe(
        target.x + target.width - 3,
        target.y + target.height - 3,
        screen_width,
        screen_height,
    )

    if abs(corner_end_x - corner_start_x) > 16 or abs(corner_end_y - corner_start_y) > 16:
        gui_backend.moveTo(corner_start_x, corner_start_y, duration=move_duration)
        sleep_fn(0.05)
        gui_backend.mouseDown(x=corner_start_x, y=corner_start_y, button="left")
        sleep_fn(0.05)
        gui_backend.moveTo(corner_end_x, corner_end_y, duration=drag_duration)
        sleep_fn(0.05)
        gui_backend.mouseUp(x=corner_end_x, y=corner_end_y, button="left")


def _get_logical_screen_size() -> tuple[int, int] | None:
    try:
        import pyautogui

        size = pyautogui.size()
        return int(size[0]), int(size[1])
    except Exception:
        return None


def _run_osascript(script: str, timeout: float = 5.0, *, label: str = "osascript") -> str | None:
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            if err:
                print(f"[window] warning ({label}): {err[:220]}")
            return None
        return proc.stdout.strip()
    except Exception as exc:
        print(f"[window] warning ({label}): {type(exc).__name__}: {exc}")
        return None


_IGNORED_MACOS_APPS = ("Terminal", "iTerm2", "Warp", "Alacritty", "kitty")


def _list_visible_macos_apps() -> list[str]:
    """Return names of visible foreground-capable macOS GUI apps that have at least one window."""
    ignored = ", ".join(f'"{name}"' for name in _IGNORED_MACOS_APPS)
    script = f'''
    set ignoredApps to {{{ignored}}}
    set resultNames to {{}}
    tell application "System Events"
        set procs to every application process whose background only is false and visible is true
        repeat with p in procs
            set appName to name of p
            if ignoredApps does not contain appName then
                try
                    if (count of windows of p) > 0 then
                        set end of resultNames to appName
                    end if
                end try
            end if
        end repeat
    end tell
    set AppleScript's text item delimiters to "|||"
    return resultNames as string
    '''
    raw = _run_osascript(script, label="list_apps")
    if not raw:
        return []
    return [name.strip() for name in raw.split("|||") if name.strip()]


def _get_window_bounds_macos(app_name: str) -> WindowBounds | None:
    safe_name = app_name.replace('"', '\\"')
    script = f'''
    tell application "System Events"
        tell process "{safe_name}"
            if (count of windows) > 0 then
                set w to window 1
                set {{px, py}} to position of w
                set {{sw, sh}} to size of w
                return (px as string) & "," & (py as string) & "," & (sw as string) & "," & (sh as string)
            end if
        end tell
    end tell
    return ""
    '''
    raw = _run_osascript(script, label=f"bounds:{app_name}")
    if not raw:
        return None
    try:
        parts = [int(float(v.strip())) for v in raw.split(",")]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return WindowBounds(x=parts[0], y=parts[1], width=parts[2], height=parts[3])
    except ValueError:
        return None
    return None


def arrange_windows_visible(
    config: AuraConfig,
    *,
    reason: str = "",
) -> int:
    """Exit fullscreen on visible apps and tile them side-by-side above the Dock.

    Uses macOS System Events (`size -> position -> size` so wide windows don't clamp offscreen),
    checks the resulting bounds, and falls back to real manual mouse dragging when an app resists
    scripted resizing. Never raises so window tiling cannot crash task execution.
    """
    if not config.auto_tile_windows or config.dry_run:
        return 0
    if sys.platform != "darwin":
        return 0

    screen = _get_logical_screen_size()
    if screen is None:
        return 0
    width, height = screen

    # Step 1: exit fullscreen on every visible app so Dock and desktop are always reachable
    exit_fs_script = '''
    tell application "System Events"
        set procs to every application process whose background only is false and visible is true
        repeat with p in procs
            try
                repeat with w in windows of p
                    try
                        if value of attribute "AXFullScreen" of w is true then
                            set value of attribute "AXFullScreen" of w to false
                        end if
                    end try
                end repeat
            end try
        end repeat
    end tell
    '''
    _run_osascript(exit_fs_script, label="exit_fullscreen")

    # Step 2: compute grid slots leaving room for menu bar and Dock
    apps = _list_visible_macos_apps()
    if not apps:
        return 0

    slots = compute_window_layout(
        len(apps),
        width,
        height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    )

    arranged = 0
    dragged = 0
    for app_name, slot in zip(apps, slots):
        safe_name = app_name.replace('"', '\\"')
        # Set size FIRST, then position, then size again to avoid macOS clamping wide windows
        resize_script = f'''
        tell application "System Events"
            tell process "{safe_name}"
                if (count of windows) > 0 then
                    set w to window 1
                    try
                        set size of w to {{{slot.width}, {slot.height}}}
                    end try
                    try
                        set position of w to {{{slot.x}, {slot.y}}}
                    end try
                    try
                        set size of w to {{{slot.width}, {slot.height}}}
                    end try
                end if
            end tell
        end tell
        '''
        _run_osascript(resize_script, label=f"tile:{app_name}")

        actual = _get_window_bounds_macos(app_name)
        if actual is not None and not bounds_match(actual, slot):
            # App ignored scripted resize/move — physically drag titlebar & bottom-right corner
            print(
                f"[window] Dragging '{app_name}' manually from {actual.as_tuple()} to {slot.as_tuple()}..."
            )
            try:
                _run_osascript(
                    f'tell application "{safe_name}" to activate',
                    label=f"activate:{app_name}",
                )
                time.sleep(0.15)
                drag_window_to_bounds(
                    actual,
                    slot,
                    width,
                    height,
                    move_duration=min(0.2, config.mouse_move_duration),
                )
                dragged += 1
            except Exception as exc:
                print(f"[window] warning (manual drag {app_name}): {exc}")
        arranged += 1

    suffix = f" ({reason})" if reason else ""
    drag_note = f", {dragged} manually dragged" if dragged else ""
    print(
        f"[window] Arranged {arranged} visible app window(s) side-by-side above the Dock"
        f"{drag_note}{suffix}."
    )
    return arranged
