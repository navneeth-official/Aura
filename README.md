# Aura — Skydive Clone MVP

Multi-subtask voice-to-desktop action loop powered by **Google AI Studio (Gemini free tier)**.

## Workflow

1. **Voice → Text (`i`)**: Records a spoken command from your microphone (or reads an audio file) and transcribes it using `gemini-transcribe-1` (`mode="smart"`), or any multimodal Gemini model configured in `.env`.
2. **Screenshot → Multi-Step Action Plan JSON (`ii`)**: Captures the current screen and sends it with the transcribed command to `gemini-3.5-flash-lite` (configurable) to produce an ordered [`ActionPlan`](aura/schemas.py) JSON containing **every subtask** needed to complete the request (with no artificial step count limit), each with its own action type, coordinates (`0..1000` normalized), and parameters (`text`, `key`, `keys`, `scroll_amount`, etc.).
3. **Execute Each Subtask (`iii`)**: Converts normalized coordinates to your screen's logical pixel dimensions (`pyautogui.size()`) and executes each subtask in order (`move`, `click`, `double_click`, `right_click`, `type`, `press`, `hotkey`, `scroll`, `wait`).
4. **Verify Each Subtask & Replan From Failure (`iv`)**: After every individual subtask, waits briefly for the UI to settle, captures an updated screenshot, and asks Gemini to compare **before vs. after** (ignoring Aura's own terminal logs). If subtask `k` fails validation, execution stops immediately and Aura replans the **remaining** sequence starting from where it failed (preserving already-completed subtasks), up to `MAX_RETRIES` planning rounds.

Every run saves transparent artifacts under `runs/<timestamp>/`:
- `transcript.txt`
- `round_<r>_plan.json`
- `round_<r>_step_<s>_before.png`
- `round_<r>_step_<s>_action.json`
- `round_<r>_step_<s>_after.png`
- `round_<r>_step_<s>_validation.json`
- `round_<r>_goal_check.json`
- `run_summary.json`

## Project Layout

```text
aura/
├── config.py          # Environment & .env configuration
├── schemas.py         # Pydantic JSON schemas (ActionCommand, ActionPlan, FailureContext) + pixel mapping
├── audio.py           # Mic recording (Enter-to-stop / fixed duration) & file loader
├── screen.py          # Screenshot capture (mss with Pillow fallback)
├── gemini_client.py   # Google GenAI SDK wrapper (STT, multi-step planning, per-step validation) + Mock client
├── executor.py        # Local mouse/keyboard runner (pyautogui) with failsafe & --dry-run
├── agent.py           # Multi-subtask sequential execution, per-step validation & replan loop
└── main.py            # CLI entry point (`python -m aura`)
tests/
├── test_schemas.py
├── test_executor.py
└── test_agent.py
```

## Setup

### 1. Install dependencies (Python 3.10+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip wheel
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

### Test the full multi-step loop offline (no API key or mouse movement)

```bash
python -m aura --mock-retry
```

### Test planning + validation on your real screen without moving the mouse

```bash
python -m aura --text "Click the chat box and type Navneet Krishnan" --dry-run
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

- **macOS**: Grant **Screen Recording**, **Accessibility** (for mouse/keyboard control), and **Microphone** (for voice recording) to your Terminal/IDE. Normalized `0..1000` coordinates automatically handle Retina scaling.
- **Windows**: Normalized `0..1000` coordinates map cleanly against `pyautogui.size()` across DPI scales.
- **Linux**: X11 sessions work directly (`sudo apt-get install python3-tk scrot portaudio19-dev` may be needed for `pyautogui`/`sounddevice`). Wayland restricts synthetic input and global screen capture depending on compositor.

## Development / Tests

```bash
pip install -e ".[dev]"
pytest
```
