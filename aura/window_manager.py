"""Window layout manager: exits fullscreen, keeps all 4 edges on screen above the Dock, and handles popups/compose windows."""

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


@dataclass(frozen=True)
class WindowInfo:
    """Metadata for a single visible standard OS window."""

    app_name: str
    window_index: int  # 1-based macOS Accessibility window index
    title: str
    bounds: WindowBounds
    is_secondary: bool = False  # True for compose sheets / dialogs / extra windows


# Per-process cache so we don't repeatedly drag windows that already hit an app's minimum size
_MIN_SIZE_CACHE: dict[tuple[str, int], tuple[int, int]] = {}


def reset_window_cache() -> None:
    """Clear cached minimum-size measurements (useful between tests or major layout resets)."""
    _MIN_SIZE_CACHE.clear()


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


def clamp_bounds_to_screen(
    bounds: WindowBounds,
    screen_width: int,
    screen_height: int,
    *,
    menu_bar_height: int = 28,
    dock_height: int = 84,
    gap: int = 8,
) -> WindowBounds:
    """Shift/clamp a window rectangle so ALL 4 edges stay strictly visible above the Dock."""
    usable_x = gap
    usable_y = menu_bar_height + gap
    usable_w = max(200, screen_width - 2 * gap)
    usable_h = max(200, screen_height - menu_bar_height - dock_height - 2 * gap)

    w = min(bounds.width, usable_w)
    h = min(bounds.height, usable_h)

    max_x = usable_x + usable_w - w
    max_y = usable_y + usable_h - h

    x = max(usable_x, min(max_x, bounds.x))
    y = max(usable_y, min(max_y, bounds.y))
    return WindowBounds(x=x, y=y, width=w, height=h)


def is_offscreen(
    bounds: WindowBounds,
    screen_width: int,
    screen_height: int,
    *,
    menu_bar_height: int = 28,
    dock_height: int = 84,
    gap: int = 8,
    tolerance: int = 12,
) -> bool:
    """Return True if any of the window's 4 edges falls outside the visible area above the Dock."""
    return (
        bounds.x < gap - tolerance
        or bounds.y < menu_bar_height + gap - tolerance
        or bounds.x + bounds.width > screen_width - gap + tolerance
        or bounds.y + bounds.height > screen_height - dock_height - gap + tolerance
    )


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


def _perform_drag(
    gui_backend: Any,
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    *,
    move_duration: float,
    drag_duration: float,
    sleep_fn,
) -> None:
    gui_backend.moveTo(start_x, start_y, duration=move_duration)
    sleep_fn(0.05)
    gui_backend.mouseDown(x=start_x, y=start_y, button="left")
    sleep_fn(0.05)
    gui_backend.moveTo(end_x, end_y, duration=drag_duration)
    sleep_fn(0.05)
    gui_backend.mouseUp(x=end_x, y=end_y, button="left")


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
    """Manually drag a window's visible titlebar and corner to reach target bounds.

    When moving first would push the bottom-right corner offscreen (e.g., shrinking
    a wide window and moving it right), the corner resize runs BEFORE the titlebar
    move while the corner is still visible.
    """
    if gui_backend is None:
        import pyautogui

        pyautogui.FAILSAFE = True
        gui_backend = pyautogui

    dx = target.x - current.x
    dy = target.y - current.y
    needs_move = abs(dx) > 12 or abs(dy) > 12
    needs_resize = abs(target.width - current.width) > 24 or abs(target.height - current.height) > 24

    def _is_corner_visible(bx: int, by: int, bw: int, bh: int) -> bool:
        cx = bx + bw - 3
        cy = by + bh - 3
        return 4 < cx < screen_width - 2 and 4 < cy < screen_height - 2

    eff = current
    did_resize = False
    resize_first = (
        needs_resize
        and needs_move
        and _is_corner_visible(eff.x, eff.y, eff.width, eff.height)
        and not _is_corner_visible(eff.x + dx, eff.y + dy, eff.width, eff.height)
    )

    if resize_first:
        corner_start_x, corner_start_y = _clamp_safe(
            eff.x + eff.width - 3,
            eff.y + eff.height - 3,
            screen_width,
            screen_height,
        )
        corner_end_x, corner_end_y = _clamp_safe(
            eff.x + target.width - 3,
            eff.y + target.height - 3,
            screen_width,
            screen_height,
        )
        if abs(corner_end_x - corner_start_x) > 16 or abs(corner_end_y - corner_start_y) > 16:
            _perform_drag(
                gui_backend,
                corner_start_x,
                corner_start_y,
                corner_end_x,
                corner_end_y,
                move_duration=move_duration,
                drag_duration=drag_duration,
                sleep_fn=sleep_fn,
            )
            sleep_fn(0.1)
            eff = WindowBounds(
                x=eff.x,
                y=eff.y,
                width=max(1, corner_end_x - eff.x + 3),
                height=max(1, corner_end_y - eff.y + 3),
            )
            did_resize = True

    # Move via the VISIBLE portion of the titlebar so we never click offscreen pixels
    if needs_move:
        visible_left = max(4, eff.x)
        visible_right = min(screen_width - 4, eff.x + eff.width)
        title_start_x, title_start_y = _clamp_safe(
            (visible_left + visible_right) // 2,
            eff.y + 14,
            screen_width,
            screen_height,
        )
        title_end_x, title_end_y = _clamp_safe(
            title_start_x + dx,
            title_start_y + dy,
            screen_width,
            screen_height,
        )
        _perform_drag(
            gui_backend,
            title_start_x,
            title_start_y,
            title_end_x,
            title_end_y,
            move_duration=move_duration,
            drag_duration=drag_duration,
            sleep_fn=sleep_fn,
        )
        sleep_fn(0.1)
        eff = WindowBounds(x=eff.x + dx, y=eff.y + dy, width=eff.width, height=eff.height)

    # Post-move resize (either normal move-first order, or finishing a clamped resize-first)
    still_needs_resize = (
        (not did_resize and needs_resize)
        or abs(target.width - eff.width) > 24
        or abs(target.height - eff.height) > 24
    )
    if still_needs_resize and _is_corner_visible(eff.x, eff.y, eff.width, eff.height):
        corner_start_x, corner_start_y = _clamp_safe(
            eff.x + eff.width - 3,
            eff.y + eff.height - 3,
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
            _perform_drag(
                gui_backend,
                corner_start_x,
                corner_start_y,
                corner_end_x,
                corner_end_y,
                move_duration=move_duration,
                drag_duration=drag_duration,
                sleep_fn=sleep_fn,
            )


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


def _list_standard_windows_macos() -> list[WindowInfo]:
    """List visible standard GUI windows across non-terminal apps (including Compose/dialogs)."""
    ignored = ", ".join(f'"{name}"' for name in _IGNORED_MACOS_APPS)
    script = f'''
    set ignoredApps to {{{ignored}}}
    set rows to {{}}
    tell application "System Events"
        set procs to every application process whose background only is false and visible is true
        repeat with p in procs
            set appName to name of p
            if ignoredApps does not contain appName then
                try
                    set winCount to count of windows of p
                    repeat with i from 1 to winCount
                        try
                            set w to window i
                            set isMin to false
                            try
                                if value of attribute "AXMinimized" of w is true then
                                    set isMin to true
                                end if
                            end try
                            if isMin is false then
                                set sr to ""
                                try
                                    set sr to value of attribute "AXSubrole" of w
                                end try
                                if sr is "" or sr is "AXStandardWindow" or sr is "AXDialog" then
                                    set {{px, py}} to position of w
                                    set {{sw, sh}} to size of w
                                    if sw >= 260 and sh >= 180 then
                                        set wtitle to ""
                                        try
                                            set wtitle to name of w
                                        end try
                                        set end of rows to (appName & "\t" & (i as string) & "\t" & (px as string) & "\t" & (py as string) & "\t" & (sw as string) & "\t" & (sh as string) & "\t" & wtitle)
                                    end if
                                end if
                            end if
                        end try
                    end repeat
                end try
            end if
        end repeat
    end tell
    set AppleScript's text item delimiters to linefeed
    return rows as string
    '''
    raw = _run_osascript(script, label="list_windows")
    if not raw:
        return []

    windows: list[WindowInfo] = []
    seen_apps: dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.split("\t", 6)
        if len(parts) < 6:
            continue
        try:
            app_name = parts[0].strip()
            win_idx = int(parts[1].strip())
            px = int(float(parts[2].strip()))
            py = int(float(parts[3].strip()))
            sw = int(float(parts[4].strip()))
            sh = int(float(parts[5].strip()))
            title = parts[6].strip() if len(parts) > 6 else ""
        except ValueError:
            continue
        if not app_name or sw <= 0 or sh <= 0:
            continue
        seen_apps[app_name] = seen_apps.get(app_name, 0) + 1
        windows.append(
            WindowInfo(
                app_name=app_name,
                window_index=win_idx,
                title=title,
                bounds=WindowBounds(x=px, y=py, width=sw, height=sh),
                is_secondary=seen_apps[app_name] > 1,
            )
        )
    return windows


def _get_window_bounds_macos(app_name: str, window_index: int = 1) -> WindowBounds | None:
    safe_name = app_name.replace('"', '\\"')
    script = f'''
    tell application "System Events"
        tell process "{safe_name}"
            if (count of windows) >= {window_index} then
                set w to window {window_index}
                set {{px, py}} to position of w
                set {{sw, sh}} to size of w
                return (px as string) & "," & (py as string) & "," & (sw as string) & "," & (sh as string)
            end if
        end tell
    end tell
    return ""
    '''
    raw = _run_osascript(script, label=f"bounds:{app_name}#{window_index}")
    if not raw:
        return None
    try:
        parts = [int(float(v.strip())) for v in raw.split(",")]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return WindowBounds(x=parts[0], y=parts[1], width=parts[2], height=parts[3])
    except ValueError:
        return None
    return None


def _apply_osascript_bounds(app_name: str, window_index: int, target: WindowBounds) -> None:
    safe_name = app_name.replace('"', '\\"')
    # Set size FIRST, then position, then size again so macOS doesn't clamp wide windows offscreen
    script = f'''
    tell application "System Events"
        tell process "{safe_name}"
            if (count of windows) >= {window_index} then
                set w to window {window_index}
                try
                    set size of w to {{{target.width}, {target.height}}}
                end try
                try
                    set position of w to {{{target.x}, {target.y}}}
                end try
                try
                    set size of w to {{{target.width}, {target.height}}}
                end try
            end if
        end tell
    end tell
    '''
    _run_osascript(script, label=f"tile:{app_name}#{window_index}")


def arrange_windows_visible(
    config: AuraConfig,
    *,
    reason: str = "",
) -> int:
    """Exit fullscreen, tile primary app windows, and keep ALL 4 edges of every window (including Compose/dialogs) on screen.

    Returns the number of windows that were ACTUALLY moved or resized (0 if nothing changed,
    so callers do not falsely invalidate parallel tracks' screenshots).
    """
    if not config.auto_tile_windows or config.dry_run:
        return 0
    if sys.platform != "darwin":
        return 0

    screen = _get_logical_screen_size()
    if screen is None:
        return 0
    width, height = screen

    # Step 1: exit fullscreen on every visible app so Dock and desktop stay reachable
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

    windows = _list_standard_windows_macos()
    if not windows:
        return 0

    primary_windows = [w for w in windows if not w.is_secondary]
    secondary_windows = [w for w in windows if w.is_secondary]

    slots = compute_window_layout(
        len(primary_windows),
        width,
        height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    )

    changed = 0
    dragged = 0

    # Arrange primary app windows into grid slots, clamping strictly inside all 4 screen edges
    for win, raw_slot in zip(primary_windows, slots):
        cache_key = (win.app_name, win.window_index)
        known_min = _MIN_SIZE_CACHE.get(cache_key)
        desired_w = max(raw_slot.width, known_min[0]) if known_min else raw_slot.width
        desired_h = max(raw_slot.height, known_min[1]) if known_min else raw_slot.height
        target = clamp_bounds_to_screen(
            WindowBounds(x=raw_slot.x, y=raw_slot.y, width=desired_w, height=desired_h),
            width,
            height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        )

        # Skip if already cleanly placed inside target and all 4 edges are visible
        if bounds_match(win.bounds, target, tolerance=32) and not is_offscreen(
            win.bounds,
            width,
            height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        ):
            continue

        _apply_osascript_bounds(win.app_name, win.window_index, target)
        actual = _get_window_bounds_macos(win.app_name, win.window_index) or win.bounds

        # Record true OS-enforced minimum size if app refused to shrink to raw_slot
        if actual.width > raw_slot.width + 20 or actual.height > raw_slot.height + 20:
            _MIN_SIZE_CACHE[cache_key] = (
                max(raw_slot.width, actual.width),
                max(raw_slot.height, actual.height),
            )
            # Re-clamp position so ALL 4 edges stay strictly visible even at the app's minimum size!
            clamped_target = clamp_bounds_to_screen(
                WindowBounds(x=raw_slot.x, y=raw_slot.y, width=actual.width, height=actual.height),
                width,
                height,
                menu_bar_height=config.menu_bar_reserve_px,
                dock_height=config.dock_reserve_px,
                gap=config.window_gap_px,
            )
            if not bounds_match(actual, clamped_target, tolerance=20):
                _apply_osascript_bounds(win.app_name, win.window_index, clamped_target)
                actual = _get_window_bounds_macos(win.app_name, win.window_index) or actual
            target = clamped_target

        # Fall back to manual mouse drag ONLY if a window is still genuinely offscreen or misplaced
        if is_offscreen(
            actual,
            width,
            height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        ) or not bounds_match(actual, target, tolerance=48):
            print(
                f"[window] Dragging '{win.app_name}' (#{win.window_index}) from {actual.as_tuple()} to {target.as_tuple()}..."
            )
            try:
                safe_name = win.app_name.replace('"', '\\"')
                _run_osascript(f'tell application "{safe_name}" to activate', label=f"activate:{win.app_name}")
                time.sleep(0.12)
                drag_window_to_bounds(
                    actual,
                    target,
                    width,
                    height,
                    move_duration=min(0.2, config.mouse_move_duration),
                )
                dragged += 1
            except Exception as exc:
                print(f"[window] warning (manual drag {win.app_name}): {exc}")

        if not bounds_match(win.bounds, actual, tolerance=16):
            changed += 1

    # Keep newly opened secondary windows (e.g. Mail Compose, dialogs, popups) fully inside all 4 screen edges
    for sec in secondary_windows:
        if is_offscreen(
            sec.bounds,
            width,
            height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        ):
            clamped = clamp_bounds_to_screen(
                sec.bounds,
                width,
                height,
                menu_bar_height=config.menu_bar_reserve_px,
                dock_height=config.dock_reserve_px,
                gap=config.window_gap_px,
            )
            _apply_osascript_bounds(sec.app_name, sec.window_index, clamped)
            print(
                f"[window] Repositioned secondary window '{sec.app_name}' "
                f"({sec.title or f'#{sec.window_index}'}) inside screen bounds: {clamped.as_tuple()}"
            )
            changed += 1

    if changed > 0:
        suffix = f" ({reason})" if reason else ""
        drag_note = f", {dragged} manually dragged" if dragged else ""
        print(
            f"[window] Updated {changed} window(s) with all 4 edges visible above the Dock"
            f"{drag_note}{suffix}."
        )
    return changed


def _exit_fullscreen_macos(app_name: str | None = None) -> int:
    """Exit native macOS AXFullScreen on one app or all non-terminal visible apps; return count exited."""
    ignored = ", ".join(f'"{name}"' for name in _IGNORED_MACOS_APPS)
    if app_name:
        safe_name = app_name.replace('"', '\\"')
        script = f'''
        set exitedCount to 0
        tell application "System Events"
            if exists process "{safe_name}" then
                tell process "{safe_name}"
                    try
                        repeat with w in windows
                            try
                                if value of attribute "AXFullScreen" of w is true then
                                    set value of attribute "AXFullScreen" of w to false
                                    set exitedCount to exitedCount + 1
                                end if
                            end try
                        end repeat
                    end try
                end tell
            end if
        end tell
        return exitedCount as string
        '''
    else:
        script = f'''
        set ignoredApps to {{{ignored}}}
        set exitedCount to 0
        tell application "System Events"
            set procs to every application process whose background only is false and visible is true
            repeat with p in procs
                set appName to name of p
                if ignoredApps does not contain appName then
                    try
                        repeat with w in windows of p
                            try
                                if value of attribute "AXFullScreen" of w is true then
                                    set value of attribute "AXFullScreen" of w to false
                                    set exitedCount to exitedCount + 1
                                end if
                            end try
                        end repeat
                    end try
                end if
            end repeat
        end tell
        return exitedCount as string
        '''
    raw = _run_osascript(script, label=f"exit_fullscreen:{app_name or 'all'}")
    try:
        count = int(raw) if raw else 0
    except ValueError:
        count = 0
    if count > 0:
        # Allow macOS Space transition animation to finish before resizing/minimizing
        time.sleep(0.45)
    return count


def get_frontmost_app_macos() -> str | None:
    """Return the frontmost visible non-terminal macOS app name, or None."""
    if sys.platform != "darwin":
        return None
    script = '''
    tell application "System Events"
        set procs to every application process whose frontmost is true
        if (count of procs) > 0 then
            return name of item 1 of procs
        end if
    end tell
    return ""
    '''
    name = _run_osascript(script, label="frontmost_app")
    if not name or name in _IGNORED_MACOS_APPS:
        return None
    return name


def _apply_window_bounds_with_fallback(
    config: AuraConfig,
    win: WindowInfo,
    target: WindowBounds,
    screen_width: int,
    screen_height: int,
) -> bool:
    """Resize/position a single window with minimum-size clamping and manual drag fallback.

    Returns True if the window's bounds actually changed.
    """
    cache_key = (win.app_name, win.window_index)
    known_min = _MIN_SIZE_CACHE.get(cache_key)
    desired_w = max(target.width, known_min[0]) if known_min else target.width
    desired_h = max(target.height, known_min[1]) if known_min else target.height
    clamped_goal = clamp_bounds_to_screen(
        WindowBounds(x=target.x, y=target.y, width=desired_w, height=desired_h),
        screen_width,
        screen_height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    )
    if bounds_match(win.bounds, clamped_goal, tolerance=32) and not is_offscreen(
        win.bounds,
        screen_width,
        screen_height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    ):
        return False

    _apply_osascript_bounds(win.app_name, win.window_index, clamped_goal)
    actual = _get_window_bounds_macos(win.app_name, win.window_index) or win.bounds

    if actual.width > target.width + 20 or actual.height > target.height + 20:
        _MIN_SIZE_CACHE[cache_key] = (
            max(target.width, actual.width),
            max(target.height, actual.height),
        )
        clamped_goal = clamp_bounds_to_screen(
            WindowBounds(x=target.x, y=target.y, width=actual.width, height=actual.height),
            screen_width,
            screen_height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        )
        if not bounds_match(actual, clamped_goal, tolerance=20):
            _apply_osascript_bounds(win.app_name, win.window_index, clamped_goal)
            actual = _get_window_bounds_macos(win.app_name, win.window_index) or actual

    if is_offscreen(
        actual,
        screen_width,
        screen_height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    ) or not bounds_match(actual, clamped_goal, tolerance=48):
        print(
            f"[window] Dragging '{win.app_name}' (#{win.window_index}) "
            f"from {actual.as_tuple()} to {clamped_goal.as_tuple()}..."
        )
        try:
            safe_name = win.app_name.replace('"', '\\"')
            _run_osascript(f'tell application "{safe_name}" to activate', label=f"activate:{win.app_name}")
            time.sleep(0.12)
            drag_window_to_bounds(
                actual,
                clamped_goal,
                screen_width,
                screen_height,
                move_duration=min(0.2, config.mouse_move_duration),
            )
        except Exception as exc:
            print(f"[window] warning (manual drag {win.app_name}): {exc}")

    return not bounds_match(win.bounds, actual, tolerance=16)


def maximize_frontmost_window(
    config: AuraConfig,
    *,
    reason: str = "",
) -> int:
    """Expand ONLY the active frontmost app's primary window to fill the screen above the Dock.

    Any secondary windows of the active app (e.g. Mail Compose, dialogs) are kept intact on top
    and only clamped inside all 4 screen edges if clipped. Other apps are never tiled or resized.
    """
    if not config.auto_maximize_active_window or config.dry_run:
        return 0
    if sys.platform != "darwin":
        return 0

    screen = _get_logical_screen_size()
    if screen is None:
        return 0
    width, height = screen

    # Cold-launched macOS apps (Music, TV, Steam, App Store) often take 1-3s to draw their first window.
    lower_reason = reason.lower()
    is_launch = any(k in lower_reason for k in ("dock", "launch", "open", "double_click"))
    max_attempts = 6 if is_launch else 1

    target_windows: list[WindowInfo] = []
    for attempt in range(max_attempts):
        active_app = get_frontmost_app_macos()
        windows = _list_standard_windows_macos()
        target_windows = [w for w in windows if w.app_name == active_app] if active_app else []
        if not target_windows and windows:
            first_app = windows[0].app_name
            target_windows = [w for w in windows if w.app_name == first_app]
        if target_windows:
            break
        if attempt < max_attempts - 1:
            time.sleep(0.5)

    if not target_windows:
        suffix = f" ({reason})" if reason else ""
        print(f"[window] No visible app window found to expand yet{suffix}.")
        return 0

    full_slot = compute_window_layout(
        1,
        width,
        height,
        menu_bar_height=config.menu_bar_reserve_px,
        dock_height=config.dock_reserve_px,
        gap=config.window_gap_px,
    )[0]

    changed = 0
    for win in target_windows:
        if not win.is_secondary:
            if _apply_window_bounds_with_fallback(config, win, full_slot, width, height):
                changed += 1
        elif is_offscreen(
            win.bounds,
            width,
            height,
            menu_bar_height=config.menu_bar_reserve_px,
            dock_height=config.dock_reserve_px,
            gap=config.window_gap_px,
        ):
            clamped = clamp_bounds_to_screen(
                win.bounds,
                width,
                height,
                menu_bar_height=config.menu_bar_reserve_px,
                dock_height=config.dock_reserve_px,
                gap=config.window_gap_px,
            )
            _apply_osascript_bounds(win.app_name, win.window_index, clamped)
            print(
                f"[window] Repositioned secondary window '{win.app_name}' "
                f"({win.title or f'#{win.window_index}'}) inside screen bounds: {clamped.as_tuple()}"
            )
            changed += 1

    if changed > 0:
        app_label = target_windows[0].app_name
        suffix = f" ({reason})" if reason else ""
        print(f"[window] Expanded '{app_label}' to full usable screen{suffix}.")
    return changed


def minimize_all_windows(
    config: AuraConfig,
    *,
    exclude_apps: tuple[str, ...] = (),
    reason: str = "",
) -> list[str]:
    """Minimize (or hide if an app resists minimizing) every currently UN-MINIMIZED non-terminal window.

    Exits native AXFullScreen first because macOS cannot minimize fullscreen windows directly.
    Skips already-minimized apps so they are not falsely recorded as belonging to the latest task.
    """
    if not config.auto_minimize_between_tasks or config.dry_run:
        return []
    if sys.platform != "darwin":
        return []

    _exit_fullscreen_macos()

    ignored = _IGNORED_MACOS_APPS + tuple(exclude_apps)
    ignored_list = ", ".join(f'"{name.replace(chr(34), chr(92) + chr(34))}"' for name in ignored)
    script = f'''
    set ignoredApps to {{{ignored_list}}}
    set minimizedApps to {{}}
    tell application "System Events"
        set procs to every application process whose background only is false and visible is true
        repeat with p in procs
            set appName to name of p
            if ignoredApps does not contain appName then
                set didAny to false
                set hadUnminimized to false
                try
                    set winCount to count of windows of p
                    repeat with w in windows of p
                        set isMin to false
                        try
                            if value of attribute "AXMinimized" of w is true then
                                set isMin to true
                            end if
                        end try
                        if isMin is false then
                            set hadUnminimized to true
                            try
                                set value of attribute "AXMinimized" of w to true
                                set didAny to true
                            end try
                        end if
                    end repeat
                    if hadUnminimized is true then
                        -- Verify none stayed un-minimized; hide process (Cmd+H equivalent) as fallback
                        set stillShown to false
                        repeat with w in windows of p
                            try
                                if value of attribute "AXMinimized" of w is false then
                                    set stillShown to true
                                end if
                            end try
                        end repeat
                        if (winCount > 0 and (stillShown or not didAny)) then
                            set visible of p to false
                            set didAny to true
                        end if
                    end if
                on error
                    try
                        set visible of p to false
                        set didAny to true
                    end try
                end try
                if didAny then
                    set end of minimizedApps to appName
                end if
            end if
        end repeat
    end tell
    set AppleScript's text item delimiters to linefeed
    return minimizedApps as string
    '''
    raw = _run_osascript(script, label="minimize_all")
    names = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if names:
        suffix = f" ({reason})" if reason else ""
        print(f"[window] Minimized/hid {', '.join(names)}{suffix}.")
    return names


def restore_and_tile_windows(
    config: AuraConfig,
    app_names: list[str] | None = None,
    *,
    reason: str = "",
) -> int:
    """Un-hide/un-minimize all task app windows and tile them side-by-side for final verification."""
    if not config.auto_tile_windows or config.dry_run:
        return 0
    if sys.platform != "darwin":
        return 0

    ignored_list = ", ".join(f'"{name}"' for name in _IGNORED_MACOS_APPS)
    if app_names:
        unique_names = list(dict.fromkeys(name for name in app_names if name and name not in _IGNORED_MACOS_APPS))
    else:
        unique_names = []

    if unique_names:
        target_list = ", ".join(f'"{name.replace(chr(34), chr(92) + chr(34))}"' for name in unique_names)
        restore_script = f'''
        set targetApps to {{{target_list}}}
        set restoredCount to 0
        tell application "System Events"
            repeat with appNameRef in targetApps
                set appName to (contents of appNameRef) as string
                try
                    if exists process appName then
                        set p to process appName
                        set visible of p to true
                        repeat with w in windows of p
                            try
                                if value of attribute "AXMinimized" of w is true then
                                    set value of attribute "AXMinimized" of w to false
                                end if
                                set restoredCount to restoredCount + 1
                            end try
                        end repeat
                    end if
                end try
            end repeat
        end tell
        return restoredCount as string
        '''
    else:
        restore_script = f'''
        set ignoredApps to {{{ignored_list}}}
        set restoredCount to 0
        tell application "System Events"
            set procs to every application process whose background only is false
            repeat with p in procs
                set appName to name of p
                if ignoredApps does not contain appName then
                    try
                        set visible of p to true
                        repeat with w in windows of p
                            try
                                if value of attribute "AXMinimized" of w is true then
                                    set value of attribute "AXMinimized" of w to false
                                end if
                                set restoredCount to restoredCount + 1
                            end try
                        end repeat
                    end try
                end if
            end repeat
        end tell
        return restoredCount as string
        '''

    _run_osascript(restore_script, label="restore_windows")
    time.sleep(0.5)
    reset_window_cache()
    arranged = arrange_windows_visible(config, reason=reason or "final overview of all tasks")
    if unique_names:
        print(f"[window] Restored {len(unique_names)} app(s) for final overview: {', '.join(unique_names)}.")
    return arranged

