"""Environment-backed configuration for the voice agent."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# OpenAI-compatible endpoints. Groq and Gemini have free tiers (no card needed).
LLM_PRESETS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "openai/gpt-oss-120b"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-flash-latest"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
}


def _float(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    # int8 gave the same WER as float32 and ran 1.5-1.9x faster on a Mac CPU.
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "auto")
    # Lower than the 0.5 default: on narrowband audio the default cut out the phone number.
    whisper_vad_threshold: float | None = _float("WHISPER_VAD_THRESHOLD")

    # auto = first provider with a key, in the order groq, gemini, openai. none = offline rules.
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    llm_model: str = os.getenv("LLM_MODEL", "").strip()
    llm_reasoning_effort: str = os.getenv("LLM_REASONING_EFFORT", "low").strip()
    # Used in order when the current model hits its free quota: "provider:model" or "provider".
    llm_fallbacks: str = os.getenv("LLM_FALLBACKS", "groq:openai/gpt-oss-20b,gemini").strip()
    # Cap per model call. gpt-oss counts its hidden reasoning in this budget, so going much
    # lower than ~200 risks an empty reply; brevity itself comes from the prompt.
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "250"))
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    # USD per million tokens, used only for the cost-per-call metric.
    price_llm_in: float = _float("PRICE_LLM_IN_PER_MTOK") or 0.0
    price_llm_out: float = _float("PRICE_LLM_OUT_PER_MTOK") or 0.0

    # auto = ElevenLabs if a key is set, else edge-tts, else macOS say.
    tts_engine: str = os.getenv("TTS_ENGINE", "auto").strip().lower()
    edge_fr_voice: str = os.getenv("EDGE_FR_VOICE", "fr-FR-DeniseNeural")
    edge_en_voice: str = os.getenv("EDGE_EN_VOICE", "en-GB-SoniaNeural")
    edge_rate: str = os.getenv("EDGE_RATE", "+5%")
    macos_fr_voice: str = os.getenv("MACOS_FR_VOICE", "Thomas")
    elevenlabs_api_key: str | None = os.getenv("ELEVENLABS_API_KEY")
    elevenlabs_fr_voice_id: str = os.getenv("ELEVENLABS_FR_VOICE_ID", "")
    elevenlabs_en_voice_id: str = os.getenv("ELEVENLABS_EN_VOICE_ID", "")

    business_profile: str = os.getenv("BUSINESS_PROFILE", "").strip() or str(ROOT / "businesses" / "le_petit_bistrot.json")


settings = Settings()


def resolve_llm(s: Settings = settings) -> dict | None:
    """Return {provider, base_url, api_key, model} for the configured LLM, or None (offline)."""
    if s.llm_provider in ("none", "offline", "rules"):
        return None
    order = list(LLM_PRESETS) if s.llm_provider == "auto" else [s.llm_provider]
    for name in order:
        preset = LLM_PRESETS.get(name)
        if preset is None:
            raise ValueError(f"Unknown LLM_PROVIDER {name!r}; use groq, gemini, openai, auto or none.")
        key = os.getenv(preset["key_env"], "").strip()
        if key:
            model = s.llm_model or (s.openai_model if name == "openai" else preset["model"])
            return {"provider": name, "base_url": preset["base_url"], "api_key": key, "model": model}
    return None


def resolve_llm_chain(s: Settings = settings) -> list[dict]:
    """The main LLM followed by every fallback that has a key, without duplicates."""
    first = resolve_llm(s)
    if first is None:
        return []
    chain, seen = [first], {(first["provider"], first["model"])}
    for entry in filter(None, (e.strip() for e in s.llm_fallbacks.split(","))):
        name, _, model = entry.partition(":")
        preset = LLM_PRESETS.get(name)
        key = os.getenv(preset["key_env"], "").strip() if preset else ""
        if not key:
            continue
        model = model or preset["model"]
        if (name, model) not in seen:
            seen.add((name, model))
            chain.append({"provider": name, "base_url": preset["base_url"], "api_key": key, "model": model})
    return chain
