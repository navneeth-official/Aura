"""Always-on-top desktop screen subtitle overlay (separate process so macOS Tk runs on main thread).

Receives newline-delimited JSON commands on stdin:
    {"cmd": "show", "speaker": "AURA", "text": "Got it, switching track now."}
    {"cmd": "hide"}
    {"cmd": "restore"}
    {"cmd": "clear"}
    {"cmd": "quit"}
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from typing import Any

SPEAKER_COLORS: dict[str, str] = {
    "AURA": "#38BDF8",
    "YOU": "#34D399",
    "INTERRUPT": "#FBBF24",
    "TASK": "#A78BFA",
    "LISTENING": "#22D3EE",
    "SLEEPING": "#64748B",
    "ERROR": "#F87171",
}


class SubtitleOverlay:
    """Spawns a lightweight desktop subtitle bar subprocess (safe on macOS, Linux, and Windows)."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if not self.enabled or self._proc is not None:
            return
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "aura.subtitle"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            print(f"[subtitle] Could not start desktop subtitle overlay: {exc}")
            self._proc = None

    def _send(self, payload: dict[str, Any]) -> None:
        if not self.enabled or self._proc is None or self._proc.stdin is None:
            return
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except Exception:
                pass

    def show(self, speaker: str, text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self._send({"cmd": "show", "speaker": speaker.upper(), "text": clean})

    def hide_temporarily(self) -> None:
        self._send({"cmd": "hide"})

    def restore(self) -> None:
        self._send({"cmd": "restore"})

    def clear(self) -> None:
        self._send({"cmd": "clear"})

    def close(self) -> None:
        if self._proc is None:
            return
        self._send({"cmd": "quit"})
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=1.5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None


def _run_subtitle_window() -> int:
    import tkinter as tk

    bg = "#0D1118"
    border = "#283244"
    text_fg = "#F4F7FB"
    dim_fg = "#8B97AB"

    root = tk.Tk()
    root.title("Aura Subtitles")
    root.overrideredirect(True)
    root.configure(bg=border)
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    try:
        root.attributes("-alpha", 0.90)
    except tk.TclError:
        pass

    outer = tk.Frame(root, bg=border, padx=1, pady=1)
    outer.pack(fill="both", expand=True)
    inner = tk.Frame(outer, bg=bg, padx=16, pady=9)
    inner.pack(fill="both", expand=True)

    badge_lbl = tk.Label(
        inner,
        text="AURA",
        bg=bg,
        fg=SPEAKER_COLORS["AURA"],
        font=("Helvetica", 9, "bold"),
        anchor="w",
    )
    badge_lbl.pack(side="left", padx=(0, 10))

    max_w = max(360, min(780, int(root.winfo_screenwidth() * 0.62)))
    text_lbl = tk.Label(
        inner,
        text="Ready — say 'Hey Aura'",
        bg=bg,
        fg=text_fg,
        font=("Helvetica", 12),
        anchor="w",
        justify="left",
        wraplength=max_w - 110,
    )
    text_lbl.pack(side="left", fill="x", expand=True)

    def _reposition() -> None:
        root.update_idletasks()
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        w = max(280, min(max_w, outer.winfo_reqwidth()))
        h = max(40, outer.winfo_reqheight())
        x = (sw - w) // 2
        dock_margin = 104 if sys.platform == "darwin" else 64
        y = max(40, sh - dock_margin - h)
        root.geometry(f"{w}x{h}+{x}+{y}")

    _reposition()

    cmd_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    last_update = [time.monotonic()]
    hidden_by_parent = [False]

    def _stdin_reader() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                cmd_q.put(json.loads(line))
            except Exception:
                continue
        cmd_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()

    def _poll() -> None:
        while True:
            try:
                msg = cmd_q.get_nowait()
            except queue.Empty:
                break
            if msg is None or msg.get("cmd") == "quit":
                root.destroy()
                return
            action = msg.get("cmd")
            if action == "hide":
                hidden_by_parent[0] = True
                root.withdraw()
            elif action == "restore":
                hidden_by_parent[0] = False
                root.deiconify()
                _reposition()
            elif action == "clear":
                badge_lbl.configure(text="AURA", fg=dim_fg)
                text_lbl.configure(text="")
                root.withdraw()
            elif action == "show":
                speaker = str(msg.get("speaker", "AURA")).upper()
                text = str(msg.get("text", "")).strip()
                if text:
                    badge_lbl.configure(text=speaker, fg=SPEAKER_COLORS.get(speaker, SPEAKER_COLORS["AURA"]))
                    text_lbl.configure(text=text)
                    last_update[0] = time.monotonic()
                    if not hidden_by_parent[0]:
                        root.deiconify()
                        _reposition()

        # Gentle fade-hide after 14s of inactivity for non-listening messages
        if not hidden_by_parent[0] and (time.monotonic() - last_update[0]) > 14.0:
            cur_badge = badge_lbl.cget("text")
            if cur_badge not in ("LISTENING", "INTERRUPT"):
                root.withdraw()

        root.after(60, _poll)

    root.after(60, _poll)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_subtitle_window())
