# Aura — Skydive Clone

Parallel, always-on voice-to-desktop agent powered by **Google AI Studio (Gemini free tier)**.

## Workflow

1. **Voice → Text (`i`)**: Records a spoken command from your microphone (or reads an audio file) and transcribes it using `gemini-transcribe-1` (`mode="smart"`), or any multimodal Gemini model configured in `.env`.
2. **Context Analyzer & Parallel Tracks**: Analyzes the query and current screenshot into sequential execution `tracks`. Independent workflows (e.g., *open movie in Finder/Elmedia* vs. *open Music app and play an album*) launch **concurrently** so Gemini planning, waiting, and visual verification overlap in parallel. Dependent tracks honor `depends_on`.
3. **Screenshot → Multi-Step Action Plan JSON (`ii`)**: Each track produces an ordered [`ActionPlan`](aura/schemas.py) JSON with **no limit on subtask count**, normalized `0..1000` coordinates, and `needs_fresh_screen=true` for targets not visible yet.
4. **Execute & Serialize OS Input (`iii`)**: Executes each subtask in order (`move`, `click`, `double_click`, `right_click`, `type`, `press`, `hotkey`, `scroll`, `wait`). Physical mouse/keyboard input is coordinated through a shared `input_lock`, keeping every keyboard `type` string atomic — and holding focus across `click` + `type` pairs so parallel tracks never steal focus mid-typing.
5. **Verify Each Subtask, Replan, Audit Goal & Retry (`iv`)**:
   - Compares **before vs. after** screenshots per subtask (ignoring Aura's own Terminal logs and bare dock hover tooltips).
   - If a subtask fails, stops that track and replans from the failed step.
   - Audits overall goal completion (`check_goal_complete`) before marking a track done.
   - Transient API errors (`503 UNAVAILABLE`, `429 RESOURCE_EXHAUSTED`, `504`, network drops) automatically retry with exponential backoff (`API_MAX_RETRIES=0` retries indefinitely until recovery) instead of crashing the run.
6. **Always-On Wake Word**: In default mic mode (`python -m aura`), Aura stays running after each command finishes:
   - Say **"Aura"** to wake it up for the next query (or **"Aura, open Chrome..."** in one sentence).
   - Say **"Quit Aura"** explicitly to stop it cleanly (`Ctrl+C` also aborts).

Artifacts are saved under `runs/<timestamp>/`:
- `transcript.txt`
- `decomposition.json`
- `tracks/<track_id>/` (when running multiple tracks in parallel) with `round_<r>_plan.json`, `round_<r>_step_<s>_{before.png,action.json,after.png,validation.json}`, `round_<r>_goal_check.json`, and `run_summary.json`

## Project Layout

```text
aura/
├── config.py             # Env & .env configuration (models, retries, wake word, VAD)
├── schemas.py            # ActionCommand, ActionPlan, TaskDecomposition, TrackSummary, RunSummary
├── audio.py              # Mic recording (Enter-to-stop, chunk capture, silence VAD) & file loader
├── screen.py             # Screenshot capture (mss with Pillow fallback)
├── gemini_client.py      # Resilient Google GenAI SDK wrapper (retry, STT, analyzer, planner, validator)
├── executor.py           # Local mouse/keyboard runner (pyautogui) with failsafe & --dry-run
├── agent.py              # Per-track sequential loop with atomic input_lock & goal audit
├── parallel_executor.py  # Context decomposition & parallel DAG track scheduler
├── session.py            # Persistent 'Aura' wake-word / 'Quit Aura' voice session
└── main.py               # CLI entry point (`python -m aura`)
tests/
├── test_schemas.py
├── test_executor.py
├── test_agent.py
├── test_retry_and_parallel.py
└── test_session.py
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

Edit `.env` and set `GEMINI_API_KEY`. Key optional settings:
- `TRANSCRIBE_MODEL=gemini-transcribe-1`
- `VISION_MODEL=gemini-3.5-flash-lite`
- `API_MAX_RETRIES=0` (`0` = keep retrying `503`/`429`/transient errors until success)
- `WAKE_WORD=aura` / `QUIT_PHRASE=quit aura`
- `SILENCE_RMS_THRESHOLD=300.0` (raise slightly in noisy rooms so silence isn't sent for transcription)

## Usage

```bash
# Default always-on voice mode (wakes on "Aura", exits only on "Quit Aura")
python -m aura

# Single-shot modes
python -m aura --once
python -m aura --text "Open the movie and click Music app to play the first album" --dry-run
python -m aura --audio path/to/command.wav
python -m aura --mock-retry
```

### Safety failsafe
`pyautogui.FAILSAFE` is enabled: move your mouse sharply into the **top-left corner** of the screen to abort execution immediately.

## Development / Tests

```bash
pip install -e ".[dev]"
pytest
```
