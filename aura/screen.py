"""Cross-platform screenshot capture returning PNG bytes and dimensions."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Screenshot:
    """Captured screenshot image in PNG format plus image dimensions."""

    png_bytes: bytes
    width: int
    height: int
    mime_type: str = "image/png"

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.png_bytes)
        return target


def screenshot_to_jpeg(
    shot: Screenshot,
    *,
    max_width: int = 1440,
    quality: int = 78,
) -> bytes:
    """Convert a Screenshot to a compact RGB JPEG (downscaling HiDPI/Retina captures).

    Normalized 0..1000 coordinates stay identical regardless of downscaling, while
    payload size drops ~8-15x compared to raw Retina PNGs for low-latency Live streaming.
    """
    from PIL import Image

    img = Image.open(io.BytesIO(shot.png_bytes)).convert("RGB")
    if max_width > 0 and img.width > max_width:
        scale = max_width / img.width
        new_size = (max_width, max(1, round(img.height * scale)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=max(30, min(95, quality)), optimize=True)
    return buf.getvalue()


def capture_screenshot(monitor_index: int = 1) -> Screenshot:
    """Capture the active monitor screenshot as PNG bytes.

    Uses ``mss`` for fast cross-platform capture and falls back to ``PIL.ImageGrab``
    if ``mss`` is unavailable. Note that on Retina / HiDPI displays, the image pixel
    dimensions may be larger than logical pointer coordinates — Aura's executor always
    converts Gemini's normalized 0..1000 coordinates against ``pyautogui.size()``.
    """
    try:
        import mss
        from PIL import Image

        with mss.mss() as sct:
            if monitor_index < 0 or monitor_index >= len(sct.monitors):
                raise ValueError(
                    f"monitor_index {monitor_index} out of range (0..{len(sct.monitors) - 1})"
                )
            raw = sct.grab(sct.monitors[monitor_index])
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return Screenshot(png_bytes=buf.getvalue(), width=img.width, height=img.height)
    except ImportError:
        pass

    try:
        from PIL import ImageGrab

        img = ImageGrab.grab()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Screenshot(png_bytes=buf.getvalue(), width=img.width, height=img.height)
    except Exception as exc:
        raise RuntimeError(
            "Unable to capture screenshot. Ensure mss or Pillow is installed and "
            "a display session with screen-recording permission is available."
        ) from exc


def make_placeholder_screenshot(width: int = 1280, height: int = 720, label: str = "MOCK") -> Screenshot:
    """Generate a lightweight synthetic PNG screenshot for --mock runs and tests."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, height - 40], outline=(88, 166, 255), width=3)
    draw.rectangle([520, 320, 760, 400], fill=(46, 160, 67), outline=(255, 255, 255), width=2)
    draw.text((585, 355), f"TARGET ({label})", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Screenshot(png_bytes=buf.getvalue(), width=width, height=height)
