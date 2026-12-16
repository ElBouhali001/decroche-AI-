"""French voice output: picks the best engine available.

Order in auto mode:
1. ElevenLabs, if ELEVENLABS_API_KEY and a voice ID are set (most natural, paid beyond the free quota).
2. edge-tts, Microsoft's neural voices (fr-FR-DeniseNeural by default). Free, no key, needs internet.
   It uses the Edge "read aloud" service unofficially: fine for a school demo, not for production.
3. macOS `say` (offline fallback, more robotic).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import platform
import shutil
import time

from .config import ROOT, Settings, settings as default_settings
from .speech_text import to_speech

CACHE_DIR = ROOT / "output" / "tts_cache"

# Free Microsoft neural voices worth comparing. The "Multilingual" ones are newer and more expressive.
EDGE_VOICES = {
    "fr": {"Denise": "fr-FR-DeniseNeural", "Vivienne": "fr-FR-VivienneMultilingualNeural",
           "Rémy": "fr-FR-RemyMultilingualNeural", "Henri": "fr-FR-HenriNeural"},
    "en": {"Sonia": "en-GB-SoniaNeural", "Ava": "en-US-AvaMultilingualNeural",
           "Andrew": "en-US-AndrewMultilingualNeural", "Ryan": "en-GB-RyanNeural"},
}


@dataclass
class VoiceResult:
    path: Path
    engine: str
    voice: str
    ms: float
    fallback_reason: str | None = None
    cached: bool = False


def _elevenlabs(text: str, language: str, out: Path, s: Settings) -> tuple[Path, str]:
    from .tts import TextToSpeech
    voice = s.elevenlabs_fr_voice_id if language == "fr" else s.elevenlabs_en_voice_id
    return TextToSpeech().synthesize(text, language, out.with_suffix(".mp3")), voice


def _edge(text: str, language: str, out: Path, s: Settings) -> tuple[Path, str]:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("edge-tts is not installed (pip install edge-tts).") from exc
    voice = s.edge_fr_voice if language == "fr" else s.edge_en_voice
    target = out.with_suffix(".mp3")
    target.parent.mkdir(parents=True, exist_ok=True)

    async def run() -> None:
        await edge_tts.Communicate(text, voice, rate=s.edge_rate).save(str(target))

    try:
        asyncio.run(run())
    except RuntimeError as exc:  # already inside an event loop (e.g. a notebook)
        if "event loop" not in str(exc):
            raise
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(run())
        finally:
            loop.close()
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError("edge-tts returned no audio.")
    return target, voice


def _macos(text: str, language: str, out: Path, s: Settings) -> tuple[Path, str]:
    if platform.system() != "Darwin":
        raise RuntimeError("macOS voice is only available on a Mac.")
    from .local_tts import synthesize_local
    voice = s.macos_fr_voice if language == "fr" else "Samantha"
    return synthesize_local(text, language, out.with_suffix(".wav"), voice=voice), voice


ENGINES = {"elevenlabs": _elevenlabs, "edge": _edge, "macos": _macos}


def engine_order(s: Settings) -> list[str]:
    if s.tts_engine in ENGINES:
        return [s.tts_engine] + [e for e in ("edge", "macos") if e != s.tts_engine]
    order = []
    if s.elevenlabs_api_key and s.elevenlabs_fr_voice_id:
        order.append("elevenlabs")
    return order + ["edge", "macos"]


def with_voice(s: Settings, language: str, voice: str | None) -> Settings:
    """Settings with the edge-tts voice for `language` replaced (voice = full id or a name from EDGE_VOICES)."""
    if not voice:
        return s
    voice = EDGE_VOICES.get(language, {}).get(voice, voice)
    return replace(s, **{"edge_fr_voice" if language == "fr" else "edge_en_voice": voice})


def speak(text: str, language: str, output_path: str | Path, s: Settings | None = None,
          voice: str | None = None, use_cache: bool = True) -> VoiceResult:
    """Synthesize `text` (cleaned for speech); falls back to the next engine if one fails.

    Audio is cached by (engine choice, voice, rate, text): repeated phrases such as the
    greeting play instantly instead of waiting for synthesis again.
    """
    s = with_voice(s or default_settings, language, voice)
    spoken = to_speech(text, language)
    out = Path(output_path)
    errors: list[str] = []
    for name in engine_order(s):
        started = time.perf_counter()
        voice_id = {"edge": s.edge_fr_voice if language == "fr" else s.edge_en_voice,
                    "macos": s.macos_fr_voice, "elevenlabs": s.elevenlabs_fr_voice_id}.get(name, "")
        key = hashlib.sha1(f"{name}|{voice_id}|{s.edge_rate}|{language}|{spoken}".encode()).hexdigest()[:20]
        hits = list(CACHE_DIR.glob(f"{key}.*")) if use_cache else []
        if hits:
            target = out.with_suffix(hits[0].suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hits[0], target)
            return VoiceResult(target, name, voice_id, (time.perf_counter() - started) * 1000,
                               "; ".join(errors) or None, cached=True)
        try:
            path, used_voice = ENGINES[name](spoken, language, out, s)
        except Exception as exc:  # noqa: BLE001 - try the next engine
            errors.append(f"{name}: {exc}")
            continue
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, CACHE_DIR / f"{key}{path.suffix}")
        return VoiceResult(path, name, used_voice, (time.perf_counter() - started) * 1000,
                           "; ".join(errors) or None)
    raise RuntimeError("No voice engine worked. " + " | ".join(errors))


def warm_up(phrases: list[str], language: str, s: Settings | None = None, voice: str | None = None) -> None:
    """Pre-generate fixed phrases (greeting, apologies) so they play without delay."""
    for phrase in phrases:
        try:
            speak(phrase, language, CACHE_DIR / "warmup", s, voice).path.unlink(missing_ok=True)
        except RuntimeError:
            return
        except OSError:
            continue
