from __future__ import annotations

import pytest

from aura.window_manager import (
    WindowBounds,
    bounds_match,
    clamp_bounds_to_screen,
    compute_normalized_zones,
    compute_window_layout,
    drag_window_to_bounds,
    is_offscreen,
)


def _overlaps(a: WindowBounds, b: WindowBounds) -> bool:
    return not (
        a.x + a.width <= b.x
        or b.x + b.width <= a.x
        or a.y + a.height <= b.y
        or b.y + b.height <= a.y
    )


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_compute_window_layout_no_overlap_and_preserves_dock_and_menu_bar(count: int):
    sw, sh = 1440, 900
    menu_h, dock_h, gap = 28, 84, 8
    slots = compute_window_layout(
        count,
        sw,
        sh,
        menu_bar_height=menu_h,
        dock_height=dock_h,
        gap=gap,
    )
    assert len(slots) == count
    for s in slots:
        assert s.x >= gap
        assert s.y >= menu_h + gap
        assert s.x + s.width <= sw - gap
        assert s.y + s.height <= sh - dock_h - gap
        assert s.width > 100 and s.height > 100

    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            assert not _overlaps(slots[i], slots[j]), f"Overlap: {slots[i]} vs {slots[j]}"


def test_compute_window_layout_empty_and_invalid():
    assert compute_window_layout(0, 1440, 900) == []
    with pytest.raises(ValueError):
        compute_window_layout(2, 0, 900)


def test_compute_normalized_zones_non_overlapping_within_bounds():
    zones = compute_normalized_zones(3, 1440, 900)
    assert len(zones) == 3
    for z in zones:
        assert 0 <= z.x1 < z.x2 <= 1000
        assert 0 <= z.y1 < z.y2 <= 1000
        # Dock remains uncovered
        assert z.y2 < 920


def test_bounds_match_tolerance():
    a = WindowBounds(x=10, y=40, width=700, height=760)
    b = WindowBounds(x=25, y=45, width=710, height=745)
    c = WindowBounds(x=10, y=40, width=1200, height=760)
    assert bounds_match(a, b) is True
    assert bounds_match(a, c) is False


def test_clamp_bounds_keeps_all_four_edges_visible_for_large_min_size_apps():
    # Exact TV and Photos bounds from the user's 1440x900 MacBook Pro log
    tv = WindowBounds(x=962, y=36, width=980, height=580)
    assert is_offscreen(tv, 1440, 900) is True
    tv_clamped = clamp_bounds_to_screen(tv, 1440, 900)
    assert is_offscreen(tv_clamped, 1440, 900) is False
    assert tv_clamped.x == 452  # 1440 - 8 - 980
    assert tv_clamped.x + tv_clamped.width <= 1432

    photos = WindowBounds(x=485, y=426, width=750, height=615)
    assert is_offscreen(photos, 1440, 900) is True
    photos_clamped = clamp_bounds_to_screen(photos, 1440, 900)
    assert is_offscreen(photos_clamped, 1440, 900) is False
    assert photos_clamped.y + photos_clamped.height <= 808  # 900 - 84 - 8


def test_drag_window_to_bounds_moves_titlebar_and_resizes_corner():
    calls: list[tuple] = []

    class FakeDragGUI:
        def moveTo(self, x: int, y: int, duration: float = 0.0) -> None:
            calls.append(("moveTo", x, y))

        def mouseDown(self, x: int, y: int, button: str = "left") -> None:
            calls.append(("mouseDown", x, y, button))

        def mouseUp(self, x: int, y: int, button: str = "left") -> None:
            calls.append(("mouseUp", x, y, button))

    current = WindowBounds(x=100, y=100, width=1000, height=700)
    target = WindowBounds(x=720, y=36, width=700, height=760)

    drag_window_to_bounds(
        current,
        target,
        1440,
        900,
        gui_backend=FakeDragGUI(),
        sleep_fn=lambda _: None,
    )

    # Moving first would push the bottom-right corner offscreen (720 + 1000 - 3 = 1717),
    # so drag_window_to_bounds shrinks the corner first while visible, then moves the titlebar.
    mouse_downs = [c for c in calls if c[0] == "mouseDown"]
    mouse_ups = [c for c in calls if c[0] == "mouseUp"]
    assert len(mouse_downs) == 2
    assert len(mouse_ups) == 2
    # Every drag endpoint stays strictly inside screen bounds
    for _, x, y, _ in mouse_downs + mouse_ups:
        assert 2 <= x <= 1438
        assert 2 <= y <= 898
    # First drag shrinks bottom-right corner (100+1000-3, 100+700-3) -> (100+700-3, 100+760-3)
    assert mouse_downs[0] == ("mouseDown", 1097, 797, "left")
    assert mouse_ups[0] == ("mouseUp", 797, 857, "left")
    # Second drag moves resized titlebar center (100 + 350, 114) by (+620, -64)
    assert mouse_downs[1] == ("mouseDown", 450, 114, "left")
    assert mouse_ups[1] == ("mouseUp", 1070, 50, "left")


def test_drag_window_grabs_visible_titlebar_when_window_is_clipped_right():
    calls: list[tuple] = []

    class FakeDragGUI:
        def moveTo(self, x: int, y: int, duration: float = 0.0) -> None:
            calls.append(("moveTo", x, y))

        def mouseDown(self, x: int, y: int, button: str = "left") -> None:
            calls.append(("mouseDown", x, y, button))

        def mouseUp(self, x: int, y: int, button: str = "left") -> None:
            calls.append(("mouseUp", x, y, button))

    clipped_tv = WindowBounds(x=962, y=36, width=980, height=580)
    target = clamp_bounds_to_screen(clipped_tv, 1440, 900)
    drag_window_to_bounds(
        clipped_tv,
        target,
        1440,
        900,
        gui_backend=FakeDragGUI(),
        sleep_fn=lambda _: None,
    )
    mouse_downs = [c for c in calls if c[0] == "mouseDown"]
    # Visible titlebar center is (962 + 1436) // 2 = 1199, NOT offscreen 1452!
    assert mouse_downs[0] == ("mouseDown", 1199, 50, "left")


