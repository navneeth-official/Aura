# Aura — Skydive Clone MVP (Baseline)

Minimal single-screen voice-to-desktop action loop powered by **Google AI Studio (Gemini free tier)**.

## Baseline Workflow

1. **Voice → Text (`i`)**: Records a spoken command from your microphone (or reads an audio file) and transcribes it using `gemini-transcribe-1` (`mode="smart"`), or any multimodal Gemini model configured in `.env`.
2. **Screenshot → Action JSON (`ii`)**: Captures the current screen and sends it with the transcribed command to `gemini-3.5-flash-lite` (configurable) to produce a validated [`ActionCommand`](aura/schemas.py) JSON file using normalized `0..1000` coordinates.
3. **Execute Action (`iii`)**: Converts normalized coordinates to your screen's logical pixel dimensions (`pyautogui.size()`) and performs the requested mouse/keyboard action (`move`, `click`, `double_click`, `right_click`, `type`, `press`, `hotkey`, `scroll`, `wait`).
4. **Validate & Retry (`iv`)**: Waits briefly for the UI to settle, captures the updated screenshot, and asks Gemini to compare **before vs. after**. If validation fails, feedback and the previous action JSON are fed back into step `ii` up to `MAX_RETRIES`.

Every run saves transparent artifacts under `runs/<timestamp>/`:
- `transcript.txt`
- `attempt_<n>_before.png`
- `attempt_<n>_action.json`
- `attempt_<n>_after.png`
- `attempt_<n>_validation.json`
- `run_summary.json`

## Project Layout

```text
aura/
├── config.py          # Environment & .env configuration
├── schemas.py         # Pydantic JSON schemas + normalized->pixel mapping
├── audio.py           # Mic recording (Enter-to-stop / fixed duration) & file loader
├── screen.py          # Screenshot capture (mss with Pillow fallback)
├── gemini_client.py   # Google GenAI SDK wrapper (STT, planning, validation) + Mock client
├── executor.py        # Local mouse/keyboard runner (pyautogui) with failsafe & --dry-run
├── agent.py           # 4-step baseline loop controller
└── main.py            # CLI entry point (`python -m aura`)
tests/
├── test_schemas.py
├── test_executor.py
└── test_agent.py
```

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Google AI Studio API key(s)

```bash
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` from Google AI Studio. You can optionally set separate free-tier keys (`GEMINI_TRANSCRIBE_API_KEY` and `GEMINI_VISION_API_KEY`) or override model IDs:

- `TRANSCRIBE_MODEL=gemini-transcribe-1` (or e.g. `gemini-3.5-flash-lite` for multimodal fallback)
- `VISION_MODEL=gemini-3.5-flash-lite` (fast free-tier default; can override to `gemini-3.8-flash` if desired)
- `VALIDATION_MODEL=` (optional; defaults to `VISION_MODEL`)

## Usage

### Test the full loop offline (no API key or mouse movement)

```bash
python -m aura --mock-retry
```

### Test planning + validation on your real screen without moving the mouse

```bash
python -m aura --text "Click the search bar" --dry-run
```

### Run with a pre-recorded voice command

```bash
python -m aura --audio path/to/command.wav
```

### Run with live microphone recording

```bash
# Press Enter to start recording, Enter again to stop
python -m aura

# Or record for a fixed duration
python -m aura --seconds 4
```

### Safety failsafe

`pyautogui.FAILSAFE` is enabled: move your mouse sharply into the **top-left corner** of the screen to abort execution immediately. Use `--dry-run` whenever testing a new command or prompt change.

## OS Permissions & Notes

- **macOS**: Grant **Screen Recording** and **Accessibility** (plus **Microphone** for live voice) to your Terminal/IDE. Normalized `0..1000` coordinates automatically handle Retina scaling.
- **Windows**: Normalized `0..1000` coordinates map cleanly against `pyautogui.size()` across DPI scales.
- **Linux**: X11 sessions work directly (`sudo apt-get install python3-tk scrot portaudio19-dev` may be needed for `pyautogui`/`sounddevice`). Wayland restricts synthetic input and global screen capture depending on compositor.

## Development / Tests

```bash
pip install -e ".[dev]"
pytest
```

## Planned Next Steps

This baseline intentionally handles one simple, single-screen voice command end-to-end. Next concepts to layer on incrementally:
1. Live continuous screen feed & wake-word / streaming voice (`gemini-transcribe-live-1`)
2. Task decomposition into parallel subtasks
3. Multi-screen / multi-step planning with memory
