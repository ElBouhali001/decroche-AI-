from pathlib import Path

import pytest

from backend import voice
from backend.config import Settings


def test_auto_order_prefers_elevenlabs_only_with_key_and_voice():
    assert voice.engine_order(Settings(tts_engine="auto", elevenlabs_api_key=None)) == ["edge", "macos"]
    s = Settings(tts_engine="auto", elevenlabs_api_key="k", elevenlabs_fr_voice_id="v")
    assert voice.engine_order(s)[0] == "elevenlabs"


def test_falls_back_to_next_engine(monkeypatch, tmp_path):
    def broken(*_):
        raise RuntimeError("offline")

    def fake_macos(text, language, out, s):
        path = Path(out).with_suffix(".wav")
        path.write_bytes(b"RIFF")
        return path, "Thomas"

    monkeypatch.setitem(voice.ENGINES, "edge", broken)
    monkeypatch.setitem(voice.ENGINES, "macos", fake_macos)
    result = voice.speak("Bonjour", "fr", tmp_path / "reply", Settings(tts_engine="auto", elevenlabs_api_key=None))
    assert result.engine == "macos" and "edge: offline" in result.fallback_reason


def test_raises_when_every_engine_fails(monkeypatch, tmp_path):
    def broken(*_):
        raise RuntimeError("nope")
    for name in ("edge", "macos"):
        monkeypatch.setitem(voice.ENGINES, name, broken)
    with pytest.raises(RuntimeError, match="No voice engine"):
        voice.speak("Bonjour", "fr", tmp_path / "reply", Settings(tts_engine="auto", elevenlabs_api_key=None))
