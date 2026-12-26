from __future__ import annotations

import pytest

from aura.window_manager import WindowBounds, compute_window_layout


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
