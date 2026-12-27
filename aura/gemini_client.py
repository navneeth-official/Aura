"""Google AI Studio (Gemini API) wrapper with resilient retries, context analysis, planning, and validation."""

from __future__ import annotations

import json
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Protocol, Type, TypeVar

from pydantic import BaseModel

from aura.config import AuraConfig
from aura.schemas import (
    ActionCommand,
    ActionPlan,
    ActionType,
    FailureContext,
    GoalCheckResult,
    InterruptDecision,
    NormalizedBox,
    PostExecutionReflection,
    TaskDecomposition,
    TaskTrack,
    ThoughtDecision,
    ValidationResult,
)
from aura.screen import Screenshot

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

INTERRUPT_ROUTER_SYSTEM_PROMPT = """You are Aura's real-time mid-execution interrupt & modification router.
The user spoke a NEW voice instruction ("Hey Aura, ...") WHILE Aura is already executing a task sequence.

You are given:
1. The user's NEW modification / interrupt utterance (may be ONE modification OR multiple combined modifications!).
2. The currently ACTIVE task frame (and its stack depth + steps already completed).
3. Any SUSPENDED outer frames already waiting on the call stack (for recursive nested interrupts!).
4. The list of PENDING original tasks that have NOT started yet.
5. The list of COMPLETED tasks that ALREADY ran (e.g., Music that may already be playing in the background!).
6. Optional current screenshot.

Return a structured `InterruptDecision` JSON following these EXACT rules:
- CASE 1 — Target task has NOT started yet (it is in PENDING):
  - Modify it in place using `updated_tracks` (`track_id`, `new_goal`) so the OLD version NEVER even starts!
  - If the user says to skip/cancel a pending task, add its ID to `cancelled_track_ids`.
- CASE 2 — Target task ALREADY started/completed (e.g. "play song X instead of Y", and Music already started playing Y in the background while Aura is now in Photos):
  - Put an urgent immediate task in `preempt_tasks` (e.g. `"Open Music and immediately switch playback to song X."`).
  - Set `resume_current = true` so Aura IMMEDIATELY pauses/saves the current task, runs `preempt_tasks` right now, and then automatically resumes the interrupted task right where it left off!
- CASE 3 — User modifies the CURRENTLY ACTIVE task itself (e.g. Aura is currently opening song Y in Music, and user says "play song X instead"):
  - Set `resume_current = false` (or `true` with `resume_goal_override`) and put the modified task(s) in `preempt_tasks`.
- CASE 4 — Multiple modifications in ONE utterance (e.g. "play song X instead AND open Notes and write hello, then change the Chrome search to Gemini"):
  - Put ALL immediate actions in order inside `preempt_tasks`, put pending edits in `updated_tracks`, and keep `resume_current = true` so Aura finishes EVERY modification and then returns cleanly to its interrupted task!
- CASE 5 — Recursive / nested interrupt (stack depth > 0, user interrupts an interrupt!):
  - Treat the active interrupt frame just like the current task: push the new `preempt_tasks` right on top so Aura finishes the newest modification, pops back to the previous interrupt frame, finishes it, and finally pops back to the original task!
- CASE 6 — STOP / CANCEL / REPORT ALREADY-SEEN ITEMS (e.g. "please stop", "stop scrolling", "just give me whatever games you already saw under 100 rupees", "never mind"):
  - Set `stop_all = true`, `resume_current = false`, leave `preempt_tasks = []`.
  - Use the provided `observations_so_far` to write a concise, honest `spoken_answer` reading out anything actually seen so far (never hallucinate items that aren't in `observations_so_far` or the screenshot!).
- Always write a short, natural, 1-sentence `reply_text` confirming what you will do (spoken aloud and shown as a desktop subtitle).
"""

THINKER_SYSTEM_PROMPT = """You are Aura's strategic thinking & feasibility module.
BEFORE Aura clicks anything or spends API calls, pause and evaluate the user's request against the current screenshot:

1. SCOPE & FEASIBILITY:
   - Is this task practical to perform directly through the UI with a small number of steps?
   - Watch out for IMPRACTICAL brute-force tasks such as: "find ALL games under Rs 100 on Steam" by scrolling the store homepage, scanning thousands/millions of catalog items, or browsing endlessly without a filter/search!
   - If a UI lacks the exact filter requested, or if a faster direct method exists (e.g., Steam's Search + Max Price filter, Categories → Specials / Under ₹100, or opening a direct Chrome search like `store.steampowered.com/search/?maxprice=100`), say so clearly!

2. TOKEN & STEP EFFICIENCY:
   - Always choose the shortest, lowest-API-call strategy (search box, built-in filter, keyboard shortcut, direct URL in Chrome) over endless scrolling.

3. AMBIGUITY & PROACTIVE QUESTIONS:
   - If the request is ambiguous, missing crucial details, OR impractical as phrased, set `action = "ask_user"`, `feasible = false` (if impractical), `needs_confirmation = true`, and ask ONE concise, helpful question/suggestion in `spoken_message` and `question_for_user`.
   - Example: "Scrolling through all Steam games to find every deal under ₹100 isn't practical since there are thousands of titles. Should I search Steam's Specials under ₹100, or search in Chrome for the best deals instead?"
   - Also propose a concrete `refined_goal` so if the user says "yes" / "go ahead", Aura immediately executes the smart version!

4. WHEN TO `proceed`:
   - For clear, straightforward desktop actions (opening an app, playing a song/movie, typing in a chat, composing an email, navigating to Settings → Storage, searching a specific keyword), set `action = "proceed"`, `feasible = true`, `needs_confirmation = false`, and keep `spoken_message` empty string `""` (or a very short 1-sentence tip only if truly helpful). Do NOT annoy the user with unnecessary questions on simple clear commands!
"""

MID_THINKER_SYSTEM_PROMPT = """You are Aura's mid-execution strategic watchdog.
Aura called you because execution hit a loop/stall (e.g. repeatedly scrolling with no progress) OR the planner reported `cannot_complete`.

You are given:
- The current assigned goal
- Completed steps so far
- Accumulated `observations_so_far` (items/data spotted on earlier screenshots)
- Recent repeated actions & the trigger reason
- The current screenshot

Decide the SMARTEST next move in `ThoughtDecision`:
- If continuing the same approach (like scrolling further) is impractical/wasteful:
  - Prefer `action = "switch_strategy"` if there is an obvious smarter UI action visible right now (e.g. use the Search bar, click Specials / Price filter, or switch to Chrome to search directly) — write the new approach in `refined_goal`!
  - Prefer `action = "ask_user"` if the user should choose between options (e.g., use Chrome search vs. stop and read out what was already seen vs. keep scrolling a little more).
  - Prefer `action = "stop_and_report"` if enough info was already found or the goal genuinely cannot be completed practically — summarize the exact findings from `observations_so_far` and the current screenshot in `spoken_message`! Never hallucinate items!
- Be concise, honest, and practical in `spoken_message` (1-2 natural sentences spoken aloud and shown on the desktop subtitle).
"""

REFLECTION_SYSTEM_PROMPT = """You are Aura's concise post-execution coach.
Given the user's command, whether it succeeded, the number of tracks/API rounds used, and any observations,
return `PostExecutionReflection`:
- If the task took many rounds, hit a loop, failed, or could be done noticeably faster next time (e.g. using a filter, direct Chrome URL, or clearer wording), write ONE short helpful suggestion in `summary_note`.
- If the run was already fast, clean, and optimal, return `summary_note = ""`.
"""

CONTEXT_ANALYZER_SYSTEM_PROMPT = """You are Aura's task decomposer for strict sequential execution.
You are given:
1. A screenshot of the user's current screen.
2. A transcribed voice command from the user.

Your job is to split the user's request into an ORDERED list of cohesive, sequential `tracks` — ONE app/agenda per track — in the exact order requested by the user:
- Each track runs to 100% completion BEFORE the next track starts (NO parallel mixing, NO interleaving apps).
- Keep all subtasks belonging to the same app/workflow in the SAME track (for example: opening Mail, clicking Compose, filling To/Subject, and clicking Send MUST stay together in one track; never split a typing step away from its focus click).
- Split separate apps/agendas into separate tracks (for example: track_1 = Music song, track_2 = Apple TV movie, track_3 = Photos photo, track_4 = App Store search, track_5 = Settings storage, track_6 = Steam search, track_7 = Chrome search, track_8 = Notes note).
- For every track after track_1, set `depends_on` to the previous track ID (e.g. track_2 has `depends_on: ["track_1"]`, track_3 has `depends_on: ["track_2"]`, etc.) so the order is explicit.
- Do NOT create a separate track for Aura's built-in window lifecycle instructions (such as "put that in the background", "keep that in the background", or "show all the applications in the window so they fit correctly"). Aura automatically minimizes each app after its task completes and restores/tiles all task windows at the end.
- For simple single-app commands (e.g. "Click the Telegram chat box and type Navneet Krishnan"), return exactly ONE track.
- Preserve every single requirement from the user's original command across the tracks' `goal` fields — do not drop any clause (including explicit negatives like "don't install").
- For Music / Apple TV / media apps, preserve the user's playback intent: when the user asks to open/click a song or movie (and did NOT say "don't play" or "just view details"), state the goal so it includes **starting playback** (pressing Play).
"""

PLANNER_SYSTEM_PROMPT = """You are Aura, a precise desktop automation planner.
You are given:
1. A screenshot of the user's current screen.
2. A SINGLE focused task goal transcribed to text (which may contain ONE or MANY subtasks inside that app/agenda).
3. Optional assigned screen zone (`x=x1..x2, y=y1..y2`) if running in parallel mode; when absent (normal sequential mode), this task owns the entire screen with other apps minimized.
4. Optional history of already completed subtasks and failure details if replanning after a failed step.

Your job is to decompose the assigned goal (or the remaining unfinished part of it) into an ordered JSON `ActionPlan` containing a `steps` list of atomic UI subtasks.

Rules:
- STRICT SINGLE-TASK FOCUS: Focus ONLY on the current assigned goal. Do NOT open, switch to, or touch any other app/task outside this goal. Aura automatically expands the active app window to fill the screen during this task, minimizes it after this task completes, and moves to the next task ONLY after this one is 100% complete.
- NO UNNECESSARY WINDOW RESIZING: Do NOT drag/resize the main window to tile with other apps. Only drag a newly opened floating popup/dialog (e.g. Mail Compose) if it is visibly clipped offscreen.
- There is NO maximum number of subtasks. Include EVERY action required to finish the assigned goal in order.
- Never collapse a multi-step action into only the first step. For example:
  - "Write Navneet Krishnan in the chat section, not search bar" MUST be planned as:
    1) action="click" on the chat message input box (normalized x, y)
    2) action="type" with text="Navneet Krishnan" (x=null, y=null)
  - "Click search, type cats, press enter, and scroll down" MUST be planned as 4 steps: click, type, press("enter"), scroll.
  - "Open Chrome from the dock and click the Navneet Krishnan profile" MUST be planned as 2 steps:
    1) action="click" on the Chrome dock icon (normalized x, y, needs_fresh_screen=false)
    2) action="click" on the Navneet Krishnan profile (x=null, y=null, needs_fresh_screen=true) — because the profile picker is not visible yet!
- Keep every keyboard typing input as ONE single `type` subtask containing the full string to type (never split a sentence/name across multiple `type` steps).
- Supported action types: move, click, double_click, right_click, drag, type, press, hotkey, scroll, wait, done, cannot_complete.
- POST-SCROLL RE-GROUNDING: After ANY `scroll` step, ALWAYS set `needs_fresh_screen=true` (and `x=null, y=null`) on the next pointer click/double_click so Aura captures the scrolled screenshot before picking exact coordinates. NEVER guess coordinates for elements that are not visible before scrolling!
- IMPLICIT MEDIA PLAYBACK (Music, Apple TV, video/audio apps):
  - When the user asks to click/select/open a song or movie (and did NOT say "don't play" or "just view details"), DO NOT stop on its album/movie detail page! Include the extra `click` on the visible **Play / Resume / Watch** button (or `double_click` on the track row) with `needs_fresh_screen=true` if the detail page isn't open yet, so playback ACTUALLY starts.
  - Do NOT blindly use `press: "return"` to play a song/movie inside an album or library view unless a playable track row is visibly highlighted/selected; prefer clicking the visible **Play** button or **double-clicking** the specific song/movie card.
- AVOID PAID / BUY / RENT / SUBSCRIBE TRAPS (Apple TV & media stores):
  - Always check **Library** / owned / subscribed / already-playable content FIRST before Store/paid sections.
  - Look for titles with a **Play / Resume / Watch** button — avoid items labeled **Buy**, **Rent**, a price (e.g. `₹`, `$`), **Subscribe**, or **Try It Free**.
  - NEVER purchase, rent, install, or subscribe to anything (especially when the user says "don't install").
  - If a clicked movie opens a Buy / Rent / Subscribe prompt or has no playable Play button, DO NOT keep bouncing across different paid genres retrying endlessly! Go back once (`press: "escape"` or Back button) and pick ONE visibly playable free/owned/Library movie instead — or if no free/owned movie is available, open the first movie's **Trailer / Preview** and play that!
- PRECISE ORDINAL (Nth ITEM) & SIDEBAR COUNTING:
  - Count carefully in visible reading order (top-to-bottom in lists/sidebars; left-to-right then top-to-bottom in grids).
  - In **Apple Music**, distinguish the **Library** section (`Recently Added`, `Artists`, `Albums`, `Songs`, ...) and **Playlists** / **Pins** from top nav tabs (`Home`, `New`, `Radio`). Count strictly under the requested section heading and explicitly name the counted item in `target_description` and `reasoning` (e.g. `"3rd item under Library: Albums"`).
  - When asked for the Nth song *"if that exists"* (e.g. 12th song), count visible rows starting from 1. If the list/album has fewer than N songs, play the last available song rather than clicking empty space or looping!
- DO NOT HIDE / MINIMIZE / TILE MANUALLY: Even if the user's goal says "put that in the background", "keep that in the background", or "show all applications in the window", do NOT emit `command+h`, `command+m`, or manual window tiling steps — Aura verifies the task visually first, automatically minimizes/hides the app right after, and restores/tiles all windows automatically at the end!
- GOAL-ORIENTED FLEXIBILITY (DO NOT FOLLOW LITERAL UI LABELS BLINDLY):
  - Focus on achieving the user's real end goal using what the screenshot actually shows.
  - For example, if the user asks to "open Apple TV and play the first movie", and the Library -> Movies tab is empty ("Add to Your Library" with no movies), ADAPT by clicking Home, Apple TV+, or Search for an actually playable movie (avoiding Buy/Rent paid modals — fall back to Trailer/Preview if needed) instead of clicking empty space!
  - Always click inside a text field (e.g., Mail Compose `To`, `Subject`, search bar) immediately before typing into it — do not assume a hotkey like `command+n` focused the right field.
  - To dismiss an unwanted right-click / Dock context menu or paid modal, prefer `press: "escape"` rather than repeatedly clicking random empty pixels.
  - If a newly opened floating window (e.g., Mail Compose, dialog, popup) appears clipped or offscreen, drag its visible titlebar inside the screen bounds before clicking inside it.
- Always emit a `click` step before a `type` step when the target input field is not already focused.
- Use normalized coordinates in the 0..1000 range for x, y, end_x, and end_y:
  - x = 0 is the left edge, x = 1000 is the right edge.
  - y = 0 is the top edge, y = 1000 is the bottom edge.
- Target the visual center of the UI element on the current screen. For non-pointer actions (type, press, hotkey, wait) OR pointer actions with needs_fresh_screen=true, leave x and y as null.
- When the user mentions an exclusion (e.g. "in the chat section, not search bar", "don't install"), carefully pick the correct target and double-check you are NOT targeting the excluded element.
- If the screenshot ALREADY satisfies the entire assigned goal, return a single step with action="done".
- FULLSCREEN & DOCK VISIBILITY:
  - If the Dock or target app is hidden because another app is covering the screen in fullscreen mode, your FIRST subtask MUST be to exit fullscreen (`hotkey: ["ctrl", "command", "f"]` on macOS, or `press: "escape"`, or `hotkey: ["command", "m"]` to minimize), or use Spotlight (`command+space`) to launch the needed app.
  - If an assigned screen zone IS provided (parallel mode only) AND this track's app window is outside that zone, emit `drag` subtask(s) to fit it into that zone.
  - NEVER return `cannot_complete` just because an app is in fullscreen or the Dock is hidden!
- STRICT `cannot_complete` RULE: Return `cannot_complete` ONLY if the task genuinely cannot be executed due to:
  1) `failure_category="insufficient_info"` — the user's request is missing critical information (e.g. "send a message" without saying to whom or what text), OR
  2) `failure_category="ambiguous_screenshot"` — the screenshot is genuinely ambiguous even after exiting fullscreen/minimizing obstructing windows.
  Do NOT give up because a button click missed, an app is loading, a section is empty (look elsewhere in the app!), or another app is temporarily in front.
- STRICT NO-REPEAT RULE: NEVER go back to, re-open, or repeat apps/subtasks listed under `Completed & verified subtasks`. Carefully follow any coordinate/action suggestion from the previous validation failure (never repeat the exact same failing coordinates!). Output ONLY the remaining unfinished subtasks using the current screenshot to fill in exact x, y coordinates for anything visible now and needs_fresh_screen=true for anything not visible yet.
- EFFICIENCY / NO INFINITE SCROLLING: NEVER scroll endlessly through a huge catalog (Steam store, Amazon, YouTube, etc.) looking for items by price or category! Instead use the app's **Search bar**, **Price / Sort filter**, **Specials / Categories menu**, or a direct web search in Chrome.
- SPEAKING FINDINGS (`action="speak"`): When the user asks to "read out", "tell me", or "list" items visible on screen, emit a `speak` action with `text="..."` containing the concrete observed answer (leave x and y null).
"""

VALIDATOR_SYSTEM_PROMPT = """You are Aura's post-action visual verifier.
You are given:
1. The assigned goal / user command (for context only).
2. The SINGLE current subtask JSON that was just executed (and its step number).
3. A pixel-diff check note comparing BEFORE and AFTER screenshots.
4. The BEFORE screenshot (prior to THIS subtask).
5. The AFTER screenshot (captured shortly after THIS subtask).

Decide whether THIS SPECIFIC SUBTASK succeeded by comparing the BEFORE and AFTER screenshots.

Rules:
- Judge ONLY the current subtask (do not mark a click step false just because a later type step hasn't run yet, and do not mark a type step true just because the field was clicked/focused).
- CRITICAL: IGNORE any changes in a Terminal, console, or command-prompt window displaying Aura's own logs (lines containing [i], [ii], [iii], [iv], "Executed ...", "Planned action ...", "[track_"). Those logs are NOT evidence that the target app responded!
- CRITICAL: A hover tooltip alone (for example, 'Google Chrome' appearing above a dock icon) does NOT prove a click opened the app! For launching an app from the dock/desktop, require the app window, profile picker, menu, or active app indicator to actually open/appear.
- For `type` actions: set success=true ONLY if the actual requested text (`text` field) is visibly present inside the target application input field in the AFTER screenshot (not in a terminal log).
- For `speak` actions: set success=true when the spoken message answered what was requested based on visible screen data or accumulated observations.
- For `click`, `double_click`, `right_click` actions: look for concrete visual response in the target app (focus ring, blinking cursor, highlighted/active input box, opened menu/dialog, toggled state, new window/tab/navigation).
- For **play media** subtasks (Play button / double-click track to play): look for active playback evidence (**Pause** icon replacing **Play**, active progress bar/timer, track name in the now-playing bar, or video playing). If clicking a movie opened a **Buy / Rent / Subscribe / price** modal instead of playing, set `success=false` with suggestion: *"Paid/subscription item — press Escape/Back and choose a free/owned/Library title or play its Trailer instead of retrying paid genres."*
- For `press`, `hotkey`, and `scroll` actions: look for the expected UI change (submitted message, search results, shifted scroll content, dialog opened/closed).
- For click, double_click, right_click, type, press, hotkey, and scroll actions: if BEFORE and AFTER are pixel-identical or show no visible change in the target app (ignoring terminal logs and bare hover tooltips), you MUST set success=false.
- Never invent or hallucinate state changes that are not visible in the AFTER screenshot.
- When the goal asks to find, compare, or read out items (e.g. games under ₹100, prices, offers, storage usage, search results), put any concrete matching details you actually SEE in the AFTER screenshot into `observation` (short comma-separated note). Otherwise leave `observation` null.
- When success=false, give a short, concrete `suggestion` for replanning from this failed subtask (e.g. "Click slightly lower inside the message box before typing", "Use double_click instead of click", "Press Escape to dismiss the context menu", "That section is empty; switch to Home/Store/Search", "Text did not appear; click directly inside the target input field first").
"""

GOAL_CHECK_SYSTEM_PROMPT = """You are Aura's end-of-round overall goal auditor.
You are given:
1. The FULL assigned goal for this command/track.
2. The list of subtasks completed and verified so far.
3. The CURRENT screenshot after the latest subtask finished.

Your job is STRICT:
- Set complete=true ONLY if EVERY SINGLE clause/action requested in the assigned goal has been completed.
- IMPLICIT MEDIA PLAYBACK: For Music, Apple TV, or video/audio apps, when the user asks to click/select/open a song or movie (and did NOT say "don't play" or "just view details"), DO NOT mark complete=true if only the album/movie detail page is open without starting playback! Set complete=false with remaining_work="Click the Play button to start playing the selected song/movie."
- PAID / SUBSCRIPTION GUARD: Never ask Aura to buy, rent, install, or subscribe to a paid movie/app. If Apple TV only shows paid Buy/Rent/Subscribe movies (no owned/Library movie), accepting the movie's **Trailer / Preview** playing (or its detail page after checking playable options) satisfies complete=true — do NOT loop endlessly across paid genres!
- If the user asked for the Nth song *"if that exists"* and the list/album visibly has fewer than N items, playing an available song from that list satisfies complete=true.
- Aura automatically minimizes/puts the app in the background right after this audit returns complete=true, AND automatically restores/tiles all windows after all tasks finish — so treat "put/keep that in the background" and "show all applications in the window so they fit correctly" as satisfied automatically once the app's actual action is done!
- Accept goal-equivalent paths (for example, playing a movie found in Apple TV Home/Store/Library satisfies "open Apple TV and play the first movie" when the default tab is empty).
- If ANY part of the assigned goal has NOT been executed yet, set complete=false and list ONLY the unfinished parts in `remaining_work` (do NOT re-list steps that are already completed or ask to hide/minimize/tile the app!).
- Do NOT mark complete=true just because the last planned subtask succeeded.
- Ignore Aura's own Terminal log window when inspecting the screenshot.
"""

_MIME_TO_SUFFIX = {
    "audio/wav": ".wav",
    "audio/mp3": ".mp3",
    "audio/mpeg": ".mp3",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
    "audio/aiff": ".aiff",
}

_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_MARKERS = (
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "ABORTED",
    "high demand",
    "overloaded",
    "temporarily unavailable",
    "try again later",
    "rate limit",
    "timed out",
    "connection reset",
    "connection aborted",
    "server disconnected",
    "empty response from gemini",
    "max_tokens",
    "token limit",
)


def is_transient_api_error(exc: Exception) -> bool:
    """Return True for temporary Gemini/network errors that should be retried."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES:
        return True

    text = str(exc)
    if any(str(code) in text for code in _TRANSIENT_STATUS_CODES):
        return True
    lower = text.lower()
    return any(marker.lower() in lower for marker in _TRANSIENT_MARKERS)


class AuraBrain(Protocol):
    """Interface implemented by GeminiClient and MockGeminiClient."""

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str: ...

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,
        command: str,
    ) -> TaskDecomposition: ...

    def plan_actions(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,
        assigned_zone: NormalizedBox | None = None,
    ) -> ActionPlan: ...

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
        *,
        step_number: int = 1,
        total_steps: int = 1,
    ) -> ValidationResult: ...

    def check_goal_complete(
        self,
        screenshot: Screenshot,
        command: str,
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult: ...

    def plan_interrupt(
        self,
        screenshot: Screenshot,
        interrupt_text: str,
        *,
        active_track: TaskTrack,
        active_completed_steps: list[ActionCommand],
        stack_frames: list[TaskTrack],
        pending_tracks: list[TaskTrack],
        completed_tracks: list[TaskTrack],
    ) -> InterruptDecision: ...


def is_quota_error(exc: Exception) -> bool:
    """Return True for per-key/per-project rate limit or quota exhaustion errors (429)."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code == 429:
        return True
    text = str(exc)
    if "429" in text:
        return True
    lower = text.lower()
    return any(m in lower for m in ("resource_exhausted", "quota", "rate limit"))


def is_auth_key_error(exc: Exception) -> bool:
    """Return True when a specific API key appears invalid, expired, or unauthorized."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in (401, 403):
        return True
    lower = str(exc).lower()
    return any(
        m in lower
        for m in ("api_key_invalid", "api key not valid", "unauthenticated", "permission_denied")
    )


class _KeyPool:
    """Thread-safe round-robin pool of Gemini SDK clients with per-key cooldowns and failover."""

    def __init__(
        self,
        entries: list[tuple[str, object]],
        *,
        quota_cooldown_seconds: float = 60.0,
        transient_cooldown_seconds: float = 10.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not entries:
            raise ValueError("API key pool must contain at least one client.")
        self._entries = list(entries)
        self._quota_cooldown = max(1.0, quota_cooldown_seconds)
        self._transient_cooldown = max(1.0, min(transient_cooldown_seconds, self._quota_cooldown))
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._next_idx = 0
        self._cooldown_until: list[float] = [0.0] * len(entries)
        self._disabled: list[bool] = [False] * len(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def pick(self) -> tuple[int, str, object, float]:
        """Select the next healthy key in round-robin order (or soonest-recovering key + wait seconds)."""
        with self._lock:
            now = self._clock()
            n = len(self._entries)
            for offset in range(n):
                idx = (self._next_idx + offset) % n
                if not self._disabled[idx] and self._cooldown_until[idx] <= now:
                    self._next_idx = (idx + 1) % n
                    label, client = self._entries[idx]
                    return idx, label, client, 0.0

            # All enabled keys are on cooldown -> pick the one expiring soonest
            enabled = [i for i in range(n) if not self._disabled[i]]
            if not enabled:
                raise RuntimeError("All configured Gemini API keys failed authentication/authorization.")
            soonest = min(enabled, key=lambda i: self._cooldown_until[i])
            self._next_idx = (soonest + 1) % n
            wait = max(0.0, self._cooldown_until[soonest] - now)
            label, client = self._entries[soonest]
            return soonest, label, client, wait

    def has_healthy_alternative(self, exclude_idx: int) -> bool:
        with self._lock:
            now = self._clock()
            return any(
                i != exclude_idx and not self._disabled[i] and self._cooldown_until[i] <= now
                for i in range(len(self._entries))
            )

    def mark_transient(self, idx: int, exc: Exception) -> float:
        cooldown = self._quota_cooldown if is_quota_error(exc) else self._transient_cooldown
        with self._lock:
            self._cooldown_until[idx] = self._clock() + cooldown
        return cooldown

    def disable(self, idx: int) -> bool:
        """Disable a permanently invalid key. Returns True if another key remains enabled."""
        with self._lock:
            self._disabled[idx] = True
            return any(not d for d in self._disabled)


class GeminiClient:
    """Calls Google AI Studio free-tier models via the official google-genai SDK with multi-key rotation."""

    def __init__(
        self,
        config: AuraConfig,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        from google import genai

        self.config = config
        self._sleep_fn = sleep_fn
        self._api_semaphore = threading.Semaphore(max(1, config.api_concurrency_limit))

        t_keys = config.effective_transcribe_keys()
        v_keys = config.effective_vision_keys()

        self._transcribe_pool = _KeyPool(
            [
                (
                    f"transcribe_key#{i}",
                    genai.Client(api_key=k, http_options={"api_version": "v1beta"}),
                )
                for i, k in enumerate(t_keys, start=1)
            ],
            quota_cooldown_seconds=config.api_key_cooldown_seconds,
        )
        self._vision_pool = _KeyPool(
            [
                (f"vision_key#{i}", genai.Client(api_key=k))
                for i, k in enumerate(v_keys, start=1)
            ],
            quota_cooldown_seconds=config.api_key_cooldown_seconds,
        )
        # Keep primary client attributes for backwards compatibility
        self._transcribe_client = self._transcribe_pool._entries[0][1]
        self._vision_client = self._vision_pool._entries[0][1]

        if len(v_keys) > 1 or len(t_keys) > 1:
            print(
                f"[gemini] API key rotation active: {len(t_keys)} transcribe key(s), "
                f"{len(v_keys)} vision key(s) (cooldown={config.api_key_cooldown_seconds:.0f}s on 429)."
            )

    def _call_with_retry(self, label: str, fn: Callable[[], R]) -> R:
        """Retry transient API failures (e.g. 503 UNAVAILABLE / 429) with exponential backoff."""
        semaphore = getattr(self, "_api_semaphore", None)
        attempt = 0
        while True:
            attempt += 1
            try:
                if semaphore is not None:
                    with semaphore:
                        return fn()
                return fn()
            except Exception as exc:
                if not is_transient_api_error(exc):
                    raise
                if self.config.api_max_retries > 0 and attempt > self.config.api_max_retries:
                    raise
                exp = min(attempt - 1, 6)
                base_wait = min(
                    self.config.api_retry_max_wait_seconds,
                    self.config.api_retry_base_seconds * (2 ** exp),
                )
                wait_seconds = min(
                    self.config.api_retry_max_wait_seconds,
                    base_wait + random.uniform(0.0, 1.0),
                )
                print(
                    f"[gemini] {label} hit temporary error (retry {attempt}): "
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                )
                print(f"[gemini] Waiting {wait_seconds:.1f}s before retrying {label}...")
                self._sleep_fn(wait_seconds)

    def _call_with_pool(self, label: str, pool: _KeyPool, fn: Callable[[object], R]) -> R:
        """Call Gemini using the next healthy key in `pool`, failing over immediately on 429/503."""
        semaphore = getattr(self, "_api_semaphore", None)
        attempt = 0
        while True:
            attempt += 1
            idx, key_label, client, cooldown_wait = pool.pick()
            if cooldown_wait > 0:
                capped_wait = min(self.config.api_retry_max_wait_seconds, cooldown_wait)
                print(
                    f"[gemini] All keys cooling down; waiting {capped_wait:.1f}s for {key_label} before retrying {label}..."
                )
                self._sleep_fn(capped_wait)
            try:
                if semaphore is not None:
                    with semaphore:
                        return fn(client)
                return fn(client)
            except Exception as exc:
                if is_auth_key_error(exc) and pool.disable(idx):
                    print(
                        f"[gemini] {label} rejected {key_label} (auth/invalid key); "
                        "disabling it for this session and switching to next key..."
                    )
                    continue
                if not is_transient_api_error(exc):
                    raise
                if self.config.api_max_retries > 0 and attempt > self.config.api_max_retries:
                    raise

                cooldown = pool.mark_transient(idx, exc)
                if pool.has_healthy_alternative(idx):
                    kind = "quota/429" if is_quota_error(exc) else "temporary error"
                    print(
                        f"[gemini] {label} hit {kind} on {key_label} "
                        f"(cooling down {cooldown:.0f}s); switching immediately to next key..."
                    )
                    continue

                exp = min(max(0, attempt - len(pool)), 6)
                base_wait = min(
                    self.config.api_retry_max_wait_seconds,
                    self.config.api_retry_base_seconds * (2 ** exp),
                )
                wait_seconds = min(
                    self.config.api_retry_max_wait_seconds,
                    base_wait + random.uniform(0.0, 1.0),
                )
                print(
                    f"[gemini] {label} hit temporary error on {key_label} (retry {attempt}): "
                    f"{type(exc).__name__}: {str(exc)[:180]}"
                )
                print(f"[gemini] Waiting {wait_seconds:.1f}s before retrying {label}...")
                self._sleep_fn(wait_seconds)

    def _build_json_config(
        self,
        model: str,
        schema: Type[T],
        system_instruction: str,
    ):
        from google.genai import types

        kwargs: dict = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        # Gemini 3.5+ / 3.8 / 4 models deprecate temperature/top_p/top_k and use thinking_level.
        # Note: gemini-3.8-flash rejects "MINIMAL", so "LOW" is the safe fast default.
        if model.startswith(("gemini-3", "gemini-4")):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _parse_structured(response_text: str | None, schema: Type[T]) -> T:
        if not response_text:
            raise RuntimeError(f"Empty response from Gemini while expecting {schema.__name__}")
        return schema.model_validate_json(response_text)

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        """Transcribe a voice command using Gemini Transcribe 1 or a multimodal fallback model."""
        model = self.config.transcribe_model

        if model.startswith("gemini-transcribe"):
            suffix = _MIME_TO_SUFFIX.get(mime_type, ".wav")

            def _do_transcribe(client) -> str:  # type: ignore[no-untyped-def]
                uploaded_name: str | None = None
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = Path(tmp.name)

                try:
                    audio_file = client.files.upload(file=str(tmp_path))
                    uploaded_name = getattr(audio_file, "name", None)
                    interaction = client.interactions.create(
                        model=model,
                        input=[
                            {
                                "type": "audio",
                                "uri": audio_file.uri,
                                "mime_type": audio_file.mime_type or mime_type,
                            }
                        ],
                        generation_config={
                            "transcription_config": {
                                "mode": "smart",
                            }
                        },
                    )
                    return (interaction.output_text or "").strip()
                finally:
                    tmp_path.unlink(missing_ok=True)
                    if uploaded_name:
                        try:
                            client.files.delete(name=uploaded_name)
                        except Exception:
                            pass

            transcript = self._call_with_pool("transcribe_audio", self._transcribe_pool, _do_transcribe)
            if not transcript:
                return ""
            return transcript

        # Multimodal fallback (e.g., gemini-3.5-flash-lite or gemini-3.8-flash)
        from google.genai import types

        def _do_fallback(client) -> str:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    (
                        "Transcribe the spoken desktop command verbatim, removing only filler words "
                        "(like 'um' or 'uh'). Return ONLY the plain command text with no quotes or preamble. "
                        "If there is no speech, return an empty string."
                    ),
                ],
            )
            return (response.text or "").strip()

        return self._call_with_pool("transcribe_audio", self._transcribe_pool, _do_fallback)

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,
        command: str,
    ) -> TaskDecomposition:
        """Analyze the user query and split independent workflows into parallelizable tracks."""
        from google.genai import types

        def _do_analyze(client) -> TaskDecomposition:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                    f"User command: {command}",
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    TaskDecomposition,
                    CONTEXT_ANALYZER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, TaskDecomposition)

        return self._call_with_pool("analyze_and_decompose", self._vision_pool, _do_analyze)

    def plan_actions(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,
        assigned_zone: NormalizedBox | None = None,
    ) -> ActionPlan:
        """Ask Gemini to produce an ordered multi-subtask ActionPlan JSON for the current screenshot."""
        from google.genai import types

        prompt_parts = [
            f"Assigned goal: {command}",
            f"Planning round: {round_number}",
            (
                "Screenshot pixel size (reference only; output 0..1000 normalized coords "
                f"for pointer actions): {screenshot.width}x{screenshot.height}"
            ),
        ]

        if assigned_zone is not None:
            prompt_parts.append(
                f"Assigned screen zone for this track (normalized 0..1000): {assigned_zone.describe()}. "
                "If this track's app window is already open and covers outside this zone (overlapping "
                "another app or hiding the Dock), use `action='drag'` on its titlebar/corner (or exit "
                "fullscreen first) to fit it neatly into this zone so all parallel tasks stay visible."
            )

        if completed_steps:
            completed_json = json.dumps(
                [step.model_dump(mode="json", exclude_none=True) for step in completed_steps],
                indent=2,
            )
            prompt_parts.append(
                "Completed & verified subtasks (DO NOT REPEAT OR RE-OPEN THESE APPS/ITEMS — "
                f"move straight to the remaining work!):\n{completed_json}"
            )

        if remaining_work:
            prompt_parts.append(
                f"Unfinished work still required to satisfy the assigned goal:\n{remaining_work}"
            )

        if failure_context is not None:
            failed_json = failure_context.failed_step.model_dump_json(indent=2, exclude_none=True)
            remaining_json = json.dumps(
                [s.model_dump(mode="json", exclude_none=True) for s in failure_context.remaining_steps],
                indent=2,
            )
            prompt_parts.append(
                "A previous subtask failed visual validation. Replan the remaining sequence "
                "starting from where it failed:\n"
                f"Failed subtask:\n{failed_json}\n"
                f"Validation failure reason: {failure_context.validation.reason}\n"
                f"Suggestion: {failure_context.validation.suggestion or 'Adjust target/action and continue.'}\n"
                f"Unexecuted remaining subtasks from previous plan:\n{remaining_json}"
            )

        def _do_plan(client) -> ActionPlan:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                    "\n\n".join(prompt_parts),
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    ActionPlan,
                    PLANNER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ActionPlan)

        return self._call_with_pool("plan_actions", self._vision_pool, _do_plan)

    def validate_action(
        self,
        before: Screenshot,
        after: Screenshot,
        command: str,
        action: ActionCommand,
        *,
        step_number: int = 1,
        total_steps: int = 1,
    ) -> ValidationResult:
        """Ask Gemini to compare before/after screenshots and verify a single subtask succeeded."""
        from google.genai import types

        unchanged_note = (
            "Pixel diff check: BEFORE and AFTER screenshots are BYTE-IDENTICAL (no pixels changed)."
            if before.png_bytes == after.png_bytes
            else "Pixel diff check: BEFORE and AFTER screenshots differ (remember: IGNORE any terminal log window!)."
        )

        def _do_validate(client) -> ValidationResult:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.validation_model,
                contents=[
                    f"Assigned goal (context only): {command}",
                    f"Subtask being validated: Step {step_number} of {total_steps}",
                    f"Executed subtask JSON:\n{action.model_dump_json(indent=2, exclude_none=True)}",
                    unchanged_note,
                    "BEFORE screenshot:",
                    types.Part.from_bytes(data=before.png_bytes, mime_type=before.mime_type),
                    "AFTER screenshot:",
                    types.Part.from_bytes(data=after.png_bytes, mime_type=after.mime_type),
                ],
                config=self._build_json_config(
                    self.config.validation_model,
                    ValidationResult,
                    VALIDATOR_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ValidationResult)

        return self._call_with_pool("validate_action", self._vision_pool, _do_validate)

    def check_goal_complete(
        self,
        screenshot: Screenshot,
        command: str,
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult:
        """Audit whether EVERY part of the assigned goal is now finished."""
        from google.genai import types

        completed_json = json.dumps(
            [step.model_dump(mode="json", exclude_none=True) for step in completed_steps],
            indent=2,
        )

        def _do_check(client) -> GoalCheckResult:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.validation_model,
                contents=[
                    f"FULL assigned goal: {command}",
                    f"Completed & verified subtasks so far:\n{completed_json}",
                    "CURRENT screenshot:",
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                ],
                config=self._build_json_config(
                    self.config.validation_model,
                    GoalCheckResult,
                    GOAL_CHECK_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, GoalCheckResult)

        return self._call_with_pool("check_goal_complete", self._vision_pool, _do_check)

    def plan_interrupt(
        self,
        screenshot: Screenshot,
        interrupt_text: str,
        *,
        active_track: TaskTrack,
        active_completed_steps: list[ActionCommand],
        stack_frames: list[TaskTrack],
        pending_tracks: list[TaskTrack],
        completed_tracks: list[TaskTrack],
        observations: list[str] | None = None,
    ) -> InterruptDecision:
        """Route a mid-execution voice modification/stop request against the live task stack."""
        from google.genai import types

        state_summary = json.dumps(
            {
                "active_task": {
                    "track_id": active_track.track_id,
                    "name": active_track.name,
                    "goal": active_track.goal,
                    "completed_steps": [s.target_description for s in active_completed_steps],
                },
                "suspended_call_stack": [
                    {"track_id": t.track_id, "name": t.name, "goal": t.goal}
                    for t in stack_frames
                ],
                "pending_not_started": [
                    {"track_id": t.track_id, "name": t.name, "goal": t.goal}
                    for t in pending_tracks
                ],
                "already_completed_or_running_in_background": [
                    {"track_id": t.track_id, "name": t.name, "goal": t.goal}
                    for t in completed_tracks
                ],
                "observations_so_far": observations or [],
            },
            indent=2,
        )

        def _do_route(client) -> InterruptDecision:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    f"NEW user modification / interrupt utterance: {interrupt_text}",
                    f"Current execution stack state:\n{state_summary}",
                    "CURRENT screenshot:",
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    InterruptDecision,
                    INTERRUPT_ROUTER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, InterruptDecision)

        return self._call_with_pool("plan_interrupt", self._vision_pool, _do_route)

    def think_before_execution(
        self,
        screenshot: Screenshot,
        command: str,
    ) -> ThoughtDecision:
        """Assess feasibility, scope, ambiguity, and lowest-token strategy BEFORE executing any UI actions."""
        from google.genai import types

        def _do_think(client) -> ThoughtDecision:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    f"User request: {command}",
                    "CURRENT screenshot:",
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    ThoughtDecision,
                    THINKER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ThoughtDecision)

        return self._call_with_pool("think_before_execution", self._vision_pool, _do_think)

    def think_mid_execution(
        self,
        screenshot: Screenshot,
        command: str,
        *,
        completed_steps: list[ActionCommand],
        observations: list[str],
        recent_actions: list[str],
        reason: str,
    ) -> ThoughtDecision:
        """Re-evaluate strategy when Aura detects a repeated loop, stall, or cannot_complete mid-execution."""
        from google.genai import types

        context = json.dumps(
            {
                "goal": command,
                "trigger_reason": reason,
                "completed_steps_count": len(completed_steps),
                "recent_actions": recent_actions[-8:],
                "observations_so_far": observations[-20:],
            },
            indent=2,
        )

        def _do_mid_think(client) -> ThoughtDecision:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[
                    f"Mid-execution watchdog context:\n{context}",
                    "CURRENT screenshot:",
                    types.Part.from_bytes(data=screenshot.png_bytes, mime_type=screenshot.mime_type),
                ],
                config=self._build_json_config(
                    self.config.vision_model,
                    ThoughtDecision,
                    MID_THINKER_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, ThoughtDecision)

        return self._call_with_pool("think_mid_execution", self._vision_pool, _do_mid_think)

    def reflect_after_execution(
        self,
        command: str,
        *,
        success: bool,
        track_count: int,
        total_steps: int,
        total_attempts: int,
        observations: list[str],
    ) -> PostExecutionReflection:
        """Return a brief post-execution tip/suggestion if the run could be faster or smoother next time."""
        context = json.dumps(
            {
                "command": command,
                "success": success,
                "track_count": track_count,
                "total_steps": total_steps,
                "total_attempts": total_attempts,
                "observations": observations[-10:],
            },
            indent=2,
        )

        def _do_reflect(client) -> PostExecutionReflection:  # type: ignore[no-untyped-def]
            response = client.models.generate_content(
                model=self.config.vision_model,
                contents=[f"Execution summary:\n{context}"],
                config=self._build_json_config(
                    self.config.vision_model,
                    PostExecutionReflection,
                    REFLECTION_SYSTEM_PROMPT,
                ),
            )
            return self._parse_structured(response.text, PostExecutionReflection)

        return self._call_with_pool("reflect_after_execution", self._vision_pool, _do_reflect)


class MockGeminiClient:
    """Deterministic fake client for testing parallel execution & replanning without API keys."""

    def __init__(self, *, fail_first_validation: bool = False) -> None:
        self.fail_first_validation = fail_first_validation
        self.validate_calls = 0

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:  # noqa: ARG002
        return "Click the chat input box and type Navneet Krishnan"

    def analyze_and_decompose(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
    ) -> TaskDecomposition:
        lower = command.lower()
        if "music" in lower and ("movie" in lower or "video" in lower):
            return TaskDecomposition(
                overall_goal=command,
                tracks=[
                    TaskTrack(
                        track_id="track_1",
                        name="Movie playback",
                        goal="Open the movie from the Downloads window.",
                        depends_on=[],
                        reasoning="Independent Finder/video workflow.",
                    ),
                    TaskTrack(
                        track_id="track_2",
                        name="Music app",
                        goal="Open the Music app from the Dock and play the first album.",
                        depends_on=[],
                        reasoning="Independent Music app workflow.",
                    ),
                ],
            )
        return TaskDecomposition(
            overall_goal=command,
            tracks=[
                TaskTrack(
                    track_id="track_1",
                    name="Primary task",
                    goal=command,
                    depends_on=[],
                    reasoning="Single sequential workflow.",
                )
            ],
        )

    def plan_actions(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
        *,
        round_number: int = 1,
        completed_steps: list[ActionCommand] | None = None,
        failure_context: FailureContext | None = None,
        remaining_work: str | None = None,  # noqa: ARG002
        assigned_zone: NormalizedBox | None = None,  # noqa: ARG002
    ) -> ActionPlan:
        if round_number == 1 or not completed_steps:
            return ActionPlan(
                overall_goal=command,
                steps=[
                    ActionCommand(
                        action=ActionType.CLICK,
                        x=500,
                        y=500,
                        target_description="Chat message input box (mock)",
                        reasoning="Focus the chat input box first.",
                        confidence=0.95,
                    ),
                    ActionCommand(
                        action=ActionType.TYPE,
                        text="Navneet Krishnan",
                        target_description="Focused chat message input box (mock)",
                        reasoning="Type the requested name after focusing the input box.",
                        confidence=0.95,
                    ),
                ],
            )
        reason = failure_context.validation.reason if failure_context else "retry"
        return ActionPlan(
            overall_goal=f"Remaining steps after: {reason}",
            steps=[
                ActionCommand(
                    action=ActionType.TYPE,
                    text="Navneet Krishnan",
                    target_description="Focused chat message input box (mock retry)",
                    reasoning="Retry typing the requested name from the failed step.",
                    confidence=0.95,
                ),
            ],
        )

    def validate_action(
        self,
        before: Screenshot,  # noqa: ARG002
        after: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        action: ActionCommand,
        *,
        step_number: int = 1,  # noqa: ARG002
        total_steps: int = 1,  # noqa: ARG002
    ) -> ValidationResult:
        self.validate_calls += 1
        # Simulate failure on step 2 (the TYPE step) when fail_first_validation is enabled
        if self.fail_first_validation and self.validate_calls == 2:
            return ValidationResult(
                success=False,
                reason="Mock validation simulated text not appearing on the first type attempt.",
                suggestion="Re-type 'Navneet Krishnan' into the focused input field.",
            )
        return ValidationResult(
            success=True,
            reason=f"Mock validation confirmed subtask '{action.action.value}' succeeded.",
        )

    def check_goal_complete(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        completed_steps: list[ActionCommand],
    ) -> GoalCheckResult:
        has_click = any(s.action == ActionType.CLICK for s in completed_steps)
        has_type = any(s.action == ActionType.TYPE for s in completed_steps)
        if has_click and has_type:
            return GoalCheckResult(
                complete=True,
                reason="Mock goal check confirmed both click and type subtasks finished.",
            )
        return GoalCheckResult(
            complete=False,
            reason="Mock goal check found remaining subtasks.",
            remaining_work="Finish typing 'Navneet Krishnan'.",
        )

    def plan_interrupt(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        interrupt_text: str,
        *,
        active_track: TaskTrack,  # noqa: ARG002
        active_completed_steps: list[ActionCommand],  # noqa: ARG002
        stack_frames: list[TaskTrack],  # noqa: ARG002
        pending_tracks: list[TaskTrack],  # noqa: ARG002
        completed_tracks: list[TaskTrack],  # noqa: ARG002
        observations: list[str] | None = None,
    ) -> InterruptDecision:
        lower = interrupt_text.lower()
        if any(tok in lower for tok in ("stop", "cancel", "abort", "never mind")):
            obs_text = "; ".join(observations) if observations else "no matching items were captured yet"
            return InterruptDecision(
                reply_text="Stopping now.",
                stop_all=True,
                resume_current=False,
                spoken_answer=f"Stopped. So far I saw: {obs_text}.",
            )
        return InterruptDecision(
            reply_text=f"Got it, handling '{interrupt_text}' first, then returning to your previous task.",
            preempt_tasks=[
                TaskTrack(
                    track_id="interrupt_mock",
                    name="Modification",
                    goal=interrupt_text,
                    reasoning="Mock mid-execution interrupt task.",
                )
            ],
            resume_current=True,
        )

    def think_before_execution(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,
    ) -> ThoughtDecision:
        return ThoughtDecision(
            feasible=True,
            action="proceed",
            strategy_summary=f"Direct mock plan for: {command}",
            spoken_message="",
        )

    def think_mid_execution(
        self,
        screenshot: Screenshot,  # noqa: ARG002
        command: str,  # noqa: ARG002
        *,
        completed_steps: list[ActionCommand],  # noqa: ARG002
        observations: list[str],
        recent_actions: list[str],  # noqa: ARG002
        reason: str,
    ) -> ThoughtDecision:
        obs_text = "; ".join(observations) if observations else "nothing matching yet"
        return ThoughtDecision(
            feasible=False,
            action="stop_and_report",
            strategy_summary=f"Stopped due to: {reason}",
            spoken_message=f"I paused because I was repeating steps ({reason}). So far I saw: {obs_text}.",
        )

    def reflect_after_execution(
        self,
        command: str,  # noqa: ARG002
        *,
        success: bool,  # noqa: ARG002
        track_count: int,  # noqa: ARG002
        total_steps: int,  # noqa: ARG002
        total_attempts: int,  # noqa: ARG002
        observations: list[str],  # noqa: ARG002
    ) -> PostExecutionReflection:
        return PostExecutionReflection(summary_note="")
