"""Local mouse and keyboard executor driven by ActionCommand JSON."""

from __future__ import annotations

import time
from typing import Any

from aura.schemas import ActionCommand, ActionType, ExecutionOutcome, normalized_to_pixels


class ActionExecutor:
    """Executes an ActionCommand on the local OS using pyautogui (or dry-run logging)."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        move_duration: float = 0.25,
        gui_backend: Any | None = None,
        fallback_screen_size: tuple[int, int] = (1920, 1080),
    ) -> None:
        self.dry_run = dry_run
        self.move_duration = move_duration
        self._gui = gui_backend
        self._fallback_screen_size = fallback_screen_size

    def _get_gui(self) -> Any:
        if self._gui is not None:
            return self._gui
        try:
            import pyautogui
        except ImportError as exc:
            raise RuntimeError(
                "pyautogui is required to execute desktop actions. "
                "Install dependencies or run with --dry-run."
            ) from exc

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        self._gui = pyautogui
        return pyautogui

    def _screen_size(self) -> tuple[int, int]:
        if self.dry_run and self._gui is None:
            try:
                return tuple(self._get_gui().size())
            except Exception:
                return self._fallback_screen_size
        size = self._get_gui().size()
        return int(size[0]), int(size[1])

    def _resolve_target(self, command: ActionCommand) -> tuple[int, int]:
        if command.x is None or command.y is None:
            raise ValueError(f"Action '{command.action.value}' requires both x and y coordinates.")
        width, height = self._screen_size()
        return normalized_to_pixels(
            command.x,
            command.y,
            width,
            height,
            coordinate_space=command.coordinate_space,
        )

    def execute(self, command: ActionCommand) -> ExecutionOutcome:
        """Execute a single ActionCommand JSON object."""
        action = command.action

        if action in (ActionType.DONE, ActionType.CANNOT_COMPLETE):
            return ExecutionOutcome(
                executed=False,
                dry_run=self.dry_run,
                message=f"No OS input performed for action '{action.value}': {command.reasoning}",
            )

        if action == ActionType.SPEAK:
            spoken = (command.text or command.reasoning or "").strip()
            return ExecutionOutcome(
                executed=True,
                dry_run=self.dry_run,
                message=f"Spoke to user: {spoken}",
            )

        pixel_x: int | None = None
        pixel_y: int | None = None
        end_pixel_x: int | None = None
        end_pixel_y: int | None = None
        pointer_actions = (
            ActionType.MOVE,
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.DRAG,
        )
        if action in pointer_actions or (
            action == ActionType.SCROLL and (command.x is not None or command.y is not None)
        ):
            pixel_x, pixel_y = self._resolve_target(command)

        if action == ActionType.DRAG:
            if command.end_x is None or command.end_y is None:
                raise ValueError("Action 'drag' requires both end_x and end_y coordinates.")
            width, height = self._screen_size()
            end_pixel_x, end_pixel_y = normalized_to_pixels(
                command.end_x,
                command.end_y,
                width,
                height,
                coordinate_space=command.coordinate_space,
            )

        if self.dry_run:
            return ExecutionOutcome(
                executed=False,
                dry_run=True,
                message=self._describe_action(
                    command,
                    pixel_x,
                    pixel_y,
                    end_pixel_x,
                    end_pixel_y,
                    prefix="[DRY-RUN] Would",
                ),
                pixel_x=pixel_x,
                pixel_y=pixel_y,
            )

        gui = self._get_gui()

        if action == ActionType.MOVE:
            assert pixel_x is not None and pixel_y is not None
            gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
        elif action == ActionType.CLICK:
            assert pixel_x is not None and pixel_y is not None
            gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.08)
            gui.click(x=pixel_x, y=pixel_y, button=command.button.value)
        elif action == ActionType.DOUBLE_CLICK:
            assert pixel_x is not None and pixel_y is not None
            gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.08)
            gui.doubleClick(x=pixel_x, y=pixel_y, button=command.button.value)
        elif action == ActionType.RIGHT_CLICK:
            assert pixel_x is not None and pixel_y is not None
            gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.08)
            gui.rightClick(x=pixel_x, y=pixel_y)
        elif action == ActionType.DRAG:
            assert (
                pixel_x is not None
                and pixel_y is not None
                and end_pixel_x is not None
                and end_pixel_y is not None
            )
            drag_dur = command.drag_duration if command.drag_duration is not None else 0.45
            # Explicit mouseDown -> moveTo -> mouseUp is much more reliable than dragTo on macOS Quartz
            gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.06)
            gui.mouseDown(x=pixel_x, y=pixel_y, button=command.button.value)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.06)
            gui.moveTo(end_pixel_x, end_pixel_y, duration=drag_dur)
            if self._gui is None or self.move_duration > 0:
                time.sleep(0.06)
            gui.mouseUp(x=end_pixel_x, y=end_pixel_y, button=command.button.value)
        elif action == ActionType.TYPE:
            if not command.text:
                raise ValueError("Action 'type' requires non-empty 'text'.")
            if not command.text.isascii():
                print(
                    f"[executor] warning: non-ASCII characters in {command.text!r} "
                    "may be skipped by pyautogui.write()"
                )
            gui.write(command.text, interval=0.02)
        elif action == ActionType.PRESS:
            if not command.key:
                raise ValueError("Action 'press' requires 'key'.")
            gui.press(self._normalize_key(command.key))
        elif action == ActionType.HOTKEY:
            if not command.keys:
                raise ValueError("Action 'hotkey' requires non-empty 'keys' list.")
            gui.hotkey(*(self._normalize_key(k) for k in command.keys))
        elif action == ActionType.SCROLL:
            amount = command.scroll_amount if command.scroll_amount is not None else -5
            if pixel_x is not None and pixel_y is not None:
                gui.moveTo(pixel_x, pixel_y, duration=self.move_duration)
            gui.scroll(amount)
        elif action == ActionType.WAIT:
            time.sleep(command.wait_seconds if command.wait_seconds is not None else 1.0)
        else:
            raise ValueError(f"Unsupported action type: {action}")

        return ExecutionOutcome(
            executed=True,
            dry_run=False,
            message=self._describe_action(
                command,
                pixel_x,
                pixel_y,
                end_pixel_x,
                end_pixel_y,
                prefix="Executed",
            ),
            pixel_x=pixel_x,
            pixel_y=pixel_y,
        )

    @staticmethod
    def _normalize_key(key: str) -> str:
        normalized = key.strip().lower()
        aliases = {
            "cmd": "command",
            "meta": "command",
            "super": "command",
            "control": "ctrl",
            "return": "enter",
            "esc": "escape",
            "del": "delete",
            "opt": "option",
        }
        return aliases.get(normalized, normalized)

    @staticmethod
    def _describe_action(
        command: ActionCommand,
        pixel_x: int | None,
        pixel_y: int | None,
        end_pixel_x: int | None = None,
        end_pixel_y: int | None = None,
        *,
        prefix: str,
    ) -> str:
        coords = f" at ({pixel_x}, {pixel_y})" if pixel_x is not None and pixel_y is not None else ""
        if command.action == ActionType.DRAG:
            end_coords = (
                f"({end_pixel_x}, {end_pixel_y})"
                if end_pixel_x is not None and end_pixel_y is not None
                else "(?, ?)"
            )
            return f"{prefix} drag ({command.button.value}) from ({pixel_x}, {pixel_y}) to {end_coords} -> {command.target_description}"
        if command.action == ActionType.TYPE:
            return f"{prefix} type {command.text!r}"
        if command.action == ActionType.PRESS:
            return f"{prefix} press '{command.key}'"
        if command.action == ActionType.HOTKEY:
            return f"{prefix} hotkey {'+'.join(command.keys or [])}"
        if command.action == ActionType.SCROLL:
            return f"{prefix} scroll {command.scroll_amount}{coords}"
        if command.action == ActionType.WAIT:
            return f"{prefix} wait {command.wait_seconds}s"
        return f"{prefix} {command.action.value} ({command.button.value}){coords} -> {command.target_description}"
