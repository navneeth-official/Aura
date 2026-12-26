from __future__ import annotations

import pytest

from aura.executor import ActionExecutor
from aura.schemas import ActionCommand, ActionType, MouseButton


class FakeGUI:
    def __init__(self, width: int = 1001, height: int = 501) -> None:
        self._size = (width, height)
        self.calls: list[tuple] = []

    def size(self) -> tuple[int, int]:
        return self._size

    def moveTo(self, x: int, y: int, duration: float = 0.0) -> None:
        self.calls.append(("moveTo", x, y, duration))

    def click(self, x: int, y: int, button: str = "left") -> None:
        self.calls.append(("click", x, y, button))

    def doubleClick(self, x: int, y: int, button: str = "left") -> None:
        self.calls.append(("doubleClick", x, y, button))

    def rightClick(self, x: int, y: int) -> None:
        self.calls.append(("rightClick", x, y))

    def mouseDown(self, x: int, y: int, button: str = "left") -> None:
        self.calls.append(("mouseDown", x, y, button))

    def mouseUp(self, x: int, y: int, button: str = "left") -> None:
        self.calls.append(("mouseUp", x, y, button))

    def write(self, text: str, interval: float = 0.0) -> None:
        self.calls.append(("write", text, interval))

    def press(self, key: str) -> None:
        self.calls.append(("press", key))

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", keys))

    def scroll(self, amount: int) -> None:
        self.calls.append(("scroll", amount))


def test_executor_click_and_double_click():
    gui = FakeGUI()
    executor = ActionExecutor(gui_backend=gui, move_duration=0.1)

    out1 = executor.execute(
        ActionCommand(
            action=ActionType.CLICK,
            x=500,
            y=200,
            button=MouseButton.LEFT,
            target_description="Submit button",
            reasoning="Click Submit",
        )
    )
    assert out1.executed is True
    assert (out1.pixel_x, out1.pixel_y) == (500, 100)
    assert gui.calls == [
        ("moveTo", 500, 100, 0.1),
        ("click", 500, 100, "left"),
    ]

    gui.calls.clear()
    out2 = executor.execute(
        ActionCommand(
            action=ActionType.DOUBLE_CLICK,
            x=100,
            y=400,
            target_description="Folder",
            reasoning="Open folder",
        )
    )
    assert out2.executed is True
    assert gui.calls == [
        ("moveTo", 100, 200, 0.1),
        ("doubleClick", 100, 200, "left"),
    ]


def test_executor_keyboard_and_scroll():
    gui = FakeGUI()
    executor = ActionExecutor(gui_backend=gui, move_duration=0.0)

    executor.execute(
        ActionCommand(
            action=ActionType.TYPE,
            text="hello aura",
            target_description="Search bar",
            reasoning="Type search query",
        )
    )
    executor.execute(
        ActionCommand(
            action=ActionType.PRESS,
            key="enter",
            target_description="Active input",
            reasoning="Submit query",
        )
    )
    executor.execute(
        ActionCommand(
            action=ActionType.HOTKEY,
            keys=["ctrl", "l"],
            target_description="Browser",
            reasoning="Focus address bar",
        )
    )
    executor.execute(
        ActionCommand(
            action=ActionType.SCROLL,
            x=500,
            y=500,
            scroll_amount=-3,
            target_description="Page body",
            reasoning="Scroll down",
        )
    )

    assert gui.calls == [
        ("write", "hello aura", 0.02),
        ("press", "enter"),
        ("hotkey", ("ctrl", "l")),
        ("moveTo", 500, 250, 0.0),
        ("scroll", -3),
    ]


def test_executor_dry_run_skips_gui_calls():
    gui = FakeGUI()
    executor = ActionExecutor(dry_run=True, gui_backend=gui)
    outcome = executor.execute(
        ActionCommand(
            action=ActionType.CLICK,
            x=500,
            y=500,
            target_description="Button",
            reasoning="Test dry run",
        )
    )
    assert outcome.executed is False
    assert outcome.dry_run is True
    assert (outcome.pixel_x, outcome.pixel_y) == (500, 250)
    assert gui.calls == []


def test_executor_missing_coords_raises():
    executor = ActionExecutor(dry_run=True, gui_backend=FakeGUI())
    with pytest.raises(ValueError, match="requires both x and y"):
        executor.execute(
            ActionCommand(
                action=ActionType.CLICK,
                target_description="Missing coords",
                reasoning="Should fail fast",
            )
        )


def test_executor_done_and_cannot_complete_are_noops():
    gui = FakeGUI()
    executor = ActionExecutor(gui_backend=gui)
    for act in (ActionType.DONE, ActionType.CANNOT_COMPLETE):
        out = executor.execute(
            ActionCommand(
                action=act,
                target_description="Screen",
                reasoning="Nothing to do",
            )
        )
        assert out.executed is False
    assert gui.calls == []


def test_executor_normalizes_key_aliases():
    gui = FakeGUI()
    executor = ActionExecutor(gui_backend=gui)
    executor.execute(
        ActionCommand(
            action=ActionType.PRESS,
            key="Return",
            target_description="Chat box",
            reasoning="Send",
        )
    )
    executor.execute(
        ActionCommand(
            action=ActionType.HOTKEY,
            keys=["Cmd", "L"],
            target_description="Browser",
            reasoning="Focus URL bar",
        )
    )
    assert gui.calls == [
        ("press", "enter"),
        ("hotkey", ("command", "l")),
    ]


def test_executor_drag_uses_explicit_mousedown_move_mouseup():
    gui = FakeGUI(width=1001, height=501)
    executor = ActionExecutor(gui_backend=gui, move_duration=0.0)
    out = executor.execute(
        ActionCommand(
            action=ActionType.DRAG,
            x=200,
            y=100,
            end_x=700,
            end_y=300,
            drag_duration=0.2,
            target_description="Window titlebar",
            reasoning="Move window to right half",
        )
    )
    assert out.executed is True
    assert "drag (left) from (200, 50) to (700, 150)" in out.message
    assert gui.calls == [
        ("moveTo", 200, 50, 0.0),
        ("mouseDown", 200, 50, "left"),
        ("moveTo", 700, 150, 0.2),
        ("mouseUp", 700, 150, "left"),
    ]


def test_executor_drag_requires_end_coords():
    executor = ActionExecutor(dry_run=True, gui_backend=FakeGUI())
    with pytest.raises(ValueError, match="end_x and end_y"):
        executor.execute(
            ActionCommand(
                action=ActionType.DRAG,
                x=200,
                y=100,
                target_description="Window edge",
                reasoning="Missing end coords",
            )
        )


