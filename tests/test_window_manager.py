from __future__ import annotations

import pytest

from aura.window_manager import (
    WindowBounds,
    bounds_match,
    compute_normalized_zones,
    compute_window_layout,
    drag_window_to_bounds,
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

    # First drag moves titlebar, second drag resizes bottom-right corner
    mouse_downs = [c for c in calls if c[0] == "mouseDown"]
    mouse_ups = [c for c in calls if c[0] == "mouseUp"]
    assert len(mouse_downs) == 2
    assert len(mouse_ups) == 2
    # Titlebar grab starts near current top center (100 + 500, 100 + 14)
    assert mouse_downs[0] == ("mouseDown", 600, 114, "left")
    # Corner resize ends at target bottom-right edge (720 + 700 - 3, 36 + 760 - 3)
    assert mouse_ups[1] == ("mouseUp", 1417, 793, "left")

