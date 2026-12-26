"""Window layout manager: exits fullscreen, keeps Dock visible, and tiles open app windows."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass

from aura.config import AuraConfig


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


def _get_logical_screen_size() -> tuple[int, int] | None:
    try:
        import pyautogui

        size = pyautogui.size()
        return int(size[0]), int(size[1])
    except Exception:
        return None


def _run_osascript(script: str, timeout: float = 4.0) -> str | None:
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()
    except Exception:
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
    raw = _run_osascript(script)
    if not raw:
        return []
    return [name.strip() for name in raw.split("|||") if name.strip()]


def arrange_windows_visible(
    config: AuraConfig,
    *,
    reason: str = "",
) -> int:
    """Exit fullscreen on visible apps and arrange them side-by-side above the Dock.

    Returns the number of windows arranged (0 on non-macOS, dry-run, disabled, or error).
    Never raises — window tiling is best-effort and must not crash task execution.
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
    _run_osascript(exit_fs_script)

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

    lines = ['tell application "System Events"']
    for app_name, slot in zip(apps, slots):
        safe_name = app_name.replace('"', '\\"')
        lines.append(
            f'''
            try
                tell process "{safe_name}"
                    if (count of windows) > 0 then
                        set frontWin to window 1
                        set position of frontWin to {{{slot.x}, {slot.y}}}
                        set size of frontWin to {{{slot.width}, {slot.height}}}
                    end if
                end tell
            end try
            '''
        )
    lines.append("end tell")

    _run_osascript("\n".join(lines), timeout=5.0)
    suffix = f" ({reason})" if reason else ""
    print(f"[window] Arranged {len(apps)} visible app window(s) side-by-side above the Dock{suffix}.")
    return len(apps)
