from pathlib import Path

import pytest

from backend import voice
from backend.config import Settings


def test_auto_order_prefers_elevenlabs_only_with_key_and_voice():
    assert voice.engine_order(Settings(tts_engine="auto", elevenlabs_api_key=None)) == ["edge", "macos"]
    s = Settings(tts_engine="auto", elevenlabs_api_key="k", elevenlabs_fr_voice_id="v")
    assert voice.engine_order(s)[0] == "elevenlabs"


def test_falls_back_to_next_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "CACHE_DIR", tmp_path / "cache")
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
    monkeypatch.setattr(voice, "CACHE_DIR", tmp_path / "cache")
    def broken(*_):
        raise RuntimeError("nope")
    for name in ("edge", "macos"):
        monkeypatch.setitem(voice.ENGINES, name, broken)
    with pytest.raises(RuntimeError, match="No voice engine"):
        voice.speak("Bonjour", "fr", tmp_path / "reply", Settings(tts_engine="auto", elevenlabs_api_key=None))


def test_second_call_is_served_from_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def fake_edge(text, language, out, s):
        calls.append(text)
        path = Path(out).with_suffix(".mp3")
        path.write_bytes(b"ID3")
        return path, s.edge_fr_voice

    monkeypatch.setitem(voice.ENGINES, "edge", fake_edge)
    s = Settings(tts_engine="edge", elevenlabs_api_key=None)
    first = voice.speak("Bonjour, R-0001", "fr", tmp_path / "a", s, voice="Vivienne")
    second = voice.speak("Bonjour, R-0001", "fr", tmp_path / "b", s, voice="Vivienne")
    assert calls == ["Bonjour, R 1"] and not first.cached and second.cached
    assert first.voice == "fr-FR-VivienneMultilingualNeural" and second.path.read_bytes() == b"ID3"
