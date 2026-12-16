"""French voice output: picks the best engine available.

Order in auto mode:
1. ElevenLabs, if ELEVENLABS_API_KEY and a voice ID are set (most natural, paid beyond the free quota).
2. edge-tts, Microsoft's neural voices (fr-FR-DeniseNeural by default). Free, no key, needs internet.
   It uses the Edge "read aloud" service unofficially: fine for a school demo, not for production.
3. macOS `say` (offline fallback, more robotic).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import platform
import time

from .config import Settings, settings as default_settings


@dataclass
class VoiceResult:
    path: Path
    engine: str
    voice: str
    ms: float
    fallback_reason: str | None = None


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


def speak(text: str, language: str, output_path: str | Path, s: Settings | None = None) -> VoiceResult:
    """Synthesize `text`; falls back to the next engine if one fails. Raises if all fail."""
    s = s or default_settings
    out = Path(output_path)
    errors: list[str] = []
    for name in engine_order(s):
        started = time.perf_counter()
        try:
            path, voice = ENGINES[name](text, language, out, s)
            return VoiceResult(path, name, voice, (time.perf_counter() - started) * 1000,
                               "; ".join(errors) or None)
        except Exception as exc:  # noqa: BLE001 - try the next engine
            errors.append(f"{name}: {exc}")
    raise RuntimeError("No voice engine worked. " + " | ".join(errors))
