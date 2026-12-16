"""Pre-demo check: is everything the live demo needs actually working right now?

    python -m evaluation.preflight          # free: keys, quota memory, voice, speech model
    python -m evaluation.preflight --ping   # also sends one tiny request per model (costs 1 request each)
                                            # and shows how many requests are left today

Run it an hour before the demo, and again five minutes before.
"""

from __future__ import annotations

import argparse
import os
import time

from backend.agent import _EXHAUSTED, GREETING
from backend.config import LLM_PRESETS, resolve_llm_chain, settings

OK, WARN, FAIL = "✓", "!", "✗"


def line(mark: str, label: str, detail: str = "") -> None:
    print(f"  {mark} {label}" + (f"  — {detail}" if detail else ""))


def check_keys() -> bool:
    print("API keys (.env)")
    found = False
    for name, preset in LLM_PRESETS.items():
        key = os.getenv(preset["key_env"], "").strip()
        if key:
            found = True
            line(OK, preset["key_env"], f"{len(key)} characters")
        else:
            line(WARN if name != "groq" else FAIL, preset["key_env"], "not set")
    return found


def check_models(ping: bool) -> bool:
    print("Models, in the order the agent will use them")
    chain = resolve_llm_chain(settings)
    if not chain:
        line(FAIL, "no LLM configured", "the dashboard would run the offline rule agent")
        return False
    usable = False
    for c in chain:
        label = f"{c['provider']}:{c['model']}"
        wait = _EXHAUSTED.blocked(label)
        if wait:
            line(FAIL, label, f"out of quota for about {wait / 60:.0f} more min (remembered from an earlier call)")
            continue
        if not ping:
            line(OK, label, "not known to be out of quota (use --ping to check for real)")
            usable = True
            continue
        from openai import OpenAI
        client = OpenAI(api_key=c["api_key"], base_url=c["base_url"], max_retries=0, timeout=20)
        started = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=c["model"], messages=[{"role": "user", "content": "Réponds juste : oui"}], max_tokens=60)
            ms = (time.perf_counter() - started) * 1000
            left = raw.headers.get("x-ratelimit-remaining-requests")
            line(OK, label, f"answered in {ms:.0f} ms" + (f", {left} requests left today" if left else ""))
            usable = True
        except Exception as exc:  # noqa: BLE001
            line(FAIL, label, f"{type(exc).__name__}: {str(exc)[:120]}")
    return usable


def check_voice() -> bool:
    print("Voice")
    from backend.voice import CACHE_DIR, speak
    try:
        result = speak(GREETING["fr"].format(business="Le Petit Bistrot"), "fr", CACHE_DIR / "preflight")
        try:
            result.path.unlink(missing_ok=True)
        except OSError:
            pass
        mark = OK if result.engine in ("edge", "elevenlabs") else WARN
        detail = f"{result.engine} · {result.voice}" + (" (from cache)" if result.cached else f", {result.ms:.0f} ms")
        if result.fallback_reason:
            detail += f" — fell back because: {result.fallback_reason[:100]}"
        line(mark, "greeting synthesized", detail)
        return True
    except RuntimeError as exc:
        line(FAIL, "no voice engine worked", str(exc)[:160])
        return False


def check_stt() -> bool:
    print("Speech recognition")
    from importlib.util import find_spec
    if find_spec("faster_whisper"):
        line(OK, "faster-whisper installed", f"model {settings.whisper_model} ({settings.whisper_compute_type})")
        return True
    line(FAIL, "faster-whisper not installed", "pip install -r requirements.txt")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ping", action="store_true", help="send one tiny request per model (costs quota)")
    args = ap.parse_args()
    results = [check_keys(), check_models(args.ping), check_voice(), check_stt()]
    print()
    print("Ready for the demo." if all(results) else "Not ready: fix the ✗ lines above.")


if __name__ == "__main__":
    main()
