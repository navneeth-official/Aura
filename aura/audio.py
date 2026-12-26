"""Microphone recording and audio file loading utilities."""

from __future__ import annotations

import io
import mimetypes
import queue
import wave
from pathlib import Path

_EXTENSION_MIME_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}


def detect_audio_mime_type(path: str | Path) -> str:
    """Return the Gemini-supported audio MIME type for a local file path."""
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext in _EXTENSION_MIME_MAP:
        return _EXTENSION_MIME_MAP[ext]

    guessed, _ = mimetypes.guess_type(str(file_path))
    if guessed and guessed.startswith("audio/"):
        return guessed

    return "audio/wav"


def load_audio_file(path: str | Path) -> tuple[bytes, str]:
    """Read an audio file from disk and return (raw_bytes, mime_type)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    return file_path.read_bytes(), detect_audio_mime_type(file_path)


def _frames_to_wav_bytes(frames: list, sample_rate: int, channels: int = 1) -> bytes:
    """Encode a list of int16 numpy audio chunks into WAV bytes."""
    import numpy as np

    if not frames:
        raise RuntimeError("No audio samples were captured.")

    pcm = np.concatenate(frames, axis=0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)  # int16 = 2 bytes
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.astype(np.int16).tobytes())
    return buffer.getvalue()


def record_audio(
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    duration_seconds: float | None = None,
) -> tuple[bytes, str]:
    """Record mono int16 WAV audio from the default microphone.

    If ``duration_seconds`` is provided, records for that exact duration.
    Otherwise, starts recording immediately and stops when the user presses Enter.
    """
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for microphone recording. "
            "Install dependencies or pass --audio <file> instead."
        ) from exc

    if duration_seconds is not None:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be > 0")
        print(f"Recording for {duration_seconds:.1f}s... speak your command.")
        total_frames = int(sample_rate * duration_seconds)
        recording = sd.rec(
            total_frames,
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
        )
        sd.wait()
        return _frames_to_wav_bytes([recording], sample_rate=sample_rate, channels=channels), "audio/wav"

    audio_queue: queue.Queue = queue.Queue()

    def _callback(indata, frames, time_info, status):  # noqa: ARG001
        if status:
            print(f"[audio] warning: {status}")
        audio_queue.put(indata.copy())

    frames: list = []
    input("Press Enter to start recording your voice command...")
    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="int16",
        callback=_callback,
    ):
        input("Recording... press Enter to stop.")

    while not audio_queue.empty():
        frames.append(audio_queue.get_nowait())

    return _frames_to_wav_bytes(frames, sample_rate=sample_rate, channels=channels), "audio/wav"


def compute_rms(samples) -> float:
    """Compute root-mean-square amplitude for an int16 numpy array."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def record_chunk(
    duration_seconds: float,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> tuple[bytes, str, float]:
    """Record a short audio chunk and return (wav_bytes, mime_type, rms_level)."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for microphone recording. "
            "Install dependencies or pass --audio <file> instead."
        ) from exc

    total_frames = max(1, int(sample_rate * duration_seconds))
    recording = sd.rec(
        total_frames,
        samplerate=sample_rate,
        channels=channels,
        dtype="int16",
    )
    sd.wait()
    rms = compute_rms(recording)
    wav_bytes = _frames_to_wav_bytes([recording], sample_rate=sample_rate, channels=channels)
    return wav_bytes, "audio/wav", rms


def record_until_silence(
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    silence_rms_threshold: float = 300.0,
    silence_duration: float = 1.6,
    max_duration: float = 20.0,
    start_timeout: float = 8.0,
    block_seconds: float = 0.2,
) -> tuple[bytes, str] | None:
    """Record hands-free from microphone until speech stops, or return None if only silence."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for microphone recording. "
            "Install dependencies or pass --audio <file> instead."
        ) from exc

    block_size = max(1, int(sample_rate * block_seconds))
    frames: list = []
    heard_speech = False
    elapsed = 0.0
    trailing_silence = 0.0
    audio_queue: queue.Queue = queue.Queue()

    def _callback(indata, frame_count, time_info, status):  # noqa: ARG001
        if status:
            print(f"[audio] warning: {status}")
        audio_queue.put(indata.copy())

    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="int16",
        blocksize=block_size,
        callback=_callback,
    ):
        while elapsed < max_duration:
            try:
                chunk = audio_queue.get(timeout=block_seconds + 0.5)
            except queue.Empty:
                elapsed += block_seconds
                continue

            chunk_seconds = len(chunk) / float(sample_rate)
            elapsed += chunk_seconds
            rms = compute_rms(chunk)

            if rms >= silence_rms_threshold:
                heard_speech = True
                trailing_silence = 0.0
                frames.append(chunk)
            elif heard_speech:
                trailing_silence += chunk_seconds
                frames.append(chunk)
                if trailing_silence >= silence_duration:
                    break
            elif elapsed >= start_timeout:
                return None

    if not heard_speech or not frames:
        return None
    return _frames_to_wav_bytes(frames, sample_rate=sample_rate, channels=channels), "audio/wav"

