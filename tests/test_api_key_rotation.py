"""Unit tests for multi-API-key configuration parsing, round-robin rotation, cooldowns, and failover."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from aura.config import AuraConfig
from aura.gemini_client import GeminiClient, _KeyPool, is_auth_key_error, is_quota_error


class _ApiErr(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.code = code


def _base_config(tmp_path: Path, keys: tuple[str, ...]) -> AuraConfig:
    return AuraConfig(
        gemini_api_key=keys[0],
        transcribe_api_key=keys[0],
        vision_api_key=keys[0],
        gemini_api_keys=keys,
        transcribe_api_keys=keys,
        vision_api_keys=keys,
        runs_dir=tmp_path,
        api_max_retries=0,
        api_retry_base_seconds=1.0,
        api_retry_max_wait_seconds=10.0,
        api_key_cooldown_seconds=60.0,
    )


def _clear_gemini_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for name in list(os.environ):
        if name.startswith("GEMINI_") or name == "API_KEY_COOLDOWN_SECONDS":
            monkeypatch.delenv(name, raising=False)


def test_config_loads_numbered_keys_dedupes_and_skips_placeholders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gemini_env(monkeypatch)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=alpha\n"
        "GEMINI_API_KEY_2=beta\n"
        "GEMINI_API_KEY_3=your_api_key_3_here\n"
        "GEMINI_API_KEY_4=alpha\n"
        "GEMINI_API_KEYS=gamma, \n"
        "API_KEY_COOLDOWN_SECONDS=45\n",
        encoding="utf-8",
    )

    cfg = AuraConfig.from_env(env_file=env_file, require_api_key=True)
    assert cfg.gemini_api_keys == ("gamma", "alpha", "beta")
    assert cfg.effective_vision_keys() == ("gamma", "alpha", "beta")
    assert cfg.effective_transcribe_keys() == ("gamma", "alpha", "beta")
    assert cfg.api_key_cooldown_seconds == 45.0


def test_config_supports_per_stage_key_lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_gemini_env(monkeypatch)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=base_key\n"
        "GEMINI_VISION_API_KEYS=v1,v2,v3\n",
        encoding="utf-8",
    )
    cfg = AuraConfig.from_env(env_file=env_file, require_api_key=True)
    assert cfg.effective_transcribe_keys() == ("base_key",)
    assert cfg.effective_vision_keys() == ("v1", "v2", "v3")


def test_round_robin_and_instant_failover_on_429_and_503(tmp_path: Path) -> None:
    now = [100.0]
    sleeps: list[float] = []
    used: list[str] = []

    pool = _KeyPool(
        [("k1", "c1"), ("k2", "c2"), ("k3", "c3")],
        quota_cooldown_seconds=60.0,
        transient_cooldown_seconds=10.0,
        clock_fn=lambda: now[0],
    )
    client = object.__new__(GeminiClient)
    client.config = _base_config(tmp_path, ("k1", "k2", "k3"))
    client._sleep_fn = sleeps.append

    # Normal calls spread round-robin across k1 -> k2 -> k3 -> k1
    for _ in range(4):
        client._call_with_pool("plan_actions", pool, lambda c: used.append(str(c)))
    assert used == ["c1", "c2", "c3", "c1"]

    # k2 hits 429 -> immediately fails over to k3 with ZERO sleep!
    attempts: list[str] = []

    def flaky_429(c):
        attempts.append(str(c))
        if c == "c2":
            raise _ApiErr(429, "RESOURCE_EXHAUSTED quota exceeded")
        return f"ok:{c}"

    assert client._call_with_pool("plan_actions", pool, flaky_429) == "ok:c3"
    assert attempts == ["c2", "c3"]
    assert sleeps == []

    # k2 is still on cooldown so next healthy call skips straight past it to k1
    seen: list[str] = []
    client._call_with_pool("validate_action", pool, lambda c: seen.append(str(c)))
    assert seen == ["c1"]

    # k3 hits 503 -> immediately fails over to k1 with ZERO sleep!
    attempts2: list[str] = []

    def flaky_503(c):
        attempts2.append(str(c))
        if c == "c3":
            raise _ApiErr(503, "UNAVAILABLE high demand")
        return f"ok:{c}"

    assert client._call_with_pool("validate_action", pool, flaky_503) == "ok:c1"
    assert attempts2 == ["c3", "c1"]
    assert sleeps == []

    assert is_quota_error(_ApiErr(429, "RESOURCE_EXHAUSTED"))
    assert not is_quota_error(_ApiErr(503, "UNAVAILABLE"))


def test_invalid_key_is_disabled_and_fails_over(tmp_path: Path) -> None:
    pool = _KeyPool([("bad", "c_bad"), ("good", "c_good")])
    client = object.__new__(GeminiClient)
    client.config = _base_config(tmp_path, ("bad", "good"))
    client._sleep_fn = lambda _: None

    def fn(c):
        if c == "c_bad":
            raise _ApiErr(401, "API_KEY_INVALID")
        return "worked"

    assert client._call_with_pool("plan_actions", pool, fn) == "worked"
    assert is_auth_key_error(_ApiErr(401, "API_KEY_INVALID"))
    # Subsequent call never touches disabled bad key again
    seen: list[str] = []
    client._call_with_pool("plan_actions", pool, lambda c: seen.append(str(c)))
    assert seen == ["c_good"]


def test_all_keys_cooling_down_sleeps_bounded_time_and_recovers(tmp_path: Path) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    pool = _KeyPool(
        [("k1", "c1"), ("k2", "c2")],
        quota_cooldown_seconds=5.0,
        transient_cooldown_seconds=5.0,
        clock_fn=lambda: now[0],
    )
    client = object.__new__(GeminiClient)
    client.config = _base_config(tmp_path, ("k1", "k2"))
    client._sleep_fn = fake_sleep

    calls = 0

    def fail_first_round(c):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise _ApiErr(429, "RESOURCE_EXHAUSTED")
        return f"recovered:{c}"

    assert client._call_with_pool("plan_actions", pool, fail_first_round) == "recovered:c1"
    assert calls == 3
    assert sleeps and sum(sleeps) >= 5.0


def test_transcribe_uses_same_client_for_upload_interaction_and_delete(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []

    def _make_fake_sdk(name: str):
        return SimpleNamespace(
            files=SimpleNamespace(
                upload=lambda file: (events.append((name, "upload")), SimpleNamespace(name="f1", uri="u1", mime_type="audio/wav"))[1],
                delete=lambda name: events.append((name, "delete")),
            ),
            interactions=SimpleNamespace(
                create=lambda **kw: (events.append((name, "create")), SimpleNamespace(output_text="hello world"))[1]
            ),
        )

    c1 = _make_fake_sdk("c1")
    c2 = _make_fake_sdk("c2")
    client = object.__new__(GeminiClient)
    client.config = _base_config(tmp_path, ("k1", "k2"))
    client._sleep_fn = lambda _: None
    client._transcribe_pool = _KeyPool([("t1", c1), ("t2", c2)])

    assert client.transcribe_audio(b"abc", mime_type="audio/wav") == "hello world"
    assert events == [("c1", "upload"), ("c1", "create"), ("f1", "delete")]
