import csv
import json

import yaml

from backend.call_log import CallLogger
from backend.speech_text import to_speech


def test_references_phones_and_hours_are_speakable():
    out = to_speech("C'est confirmé (table 4) : samedi à 19h30, référence R‑0001. SMS envoyé au 06 12 34 56 78.", "fr")
    assert "R 1" in out and "R-0001" not in out
    assert "06, 12, 34, 56, 78" in out
    assert "19 heures 30" in out and "(" not in out


def test_english_text_is_left_mostly_alone():
    assert to_speech("It's confirmed for 7:30 pm, reference R-0012.", "en") == "It's confirmed for 7:30 pm, reference R 12."


def test_call_log_flag_and_audio(tmp_path):
    log = CallLogger("fr", "groq:test", "Denise", "Le Petit Bistrot", root=tmp_path)
    turn = {"caller": "Une table samedi", "agent": "C'est confirmé dimanche", "tools": [{"name": "book_table", "result": {"ok": True}}]}
    index = log.log_turn(turn, "mic")
    draft = yaml.safe_load(log.flag(index, "mauvais jour").read_text(encoding="utf-8"))
    assert draft["turns"] == [{"say": "Une table samedi"}] and draft["observed"]["tools"] == ["book_table"]
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 16000)
    wav_path = log.save_audio(index, buf.getvalue(), "Une table samedi")
    rows = list(csv.DictReader((tmp_path / "audio" / "metadata.csv").open(encoding="utf-8")))
    assert wav_path.exists() and rows[0]["quality_status"] == "needs_review" and rows[0]["duration_seconds"] == "1.0"
    events = [json.loads(l)["event"] for l in log.path.read_text(encoding="utf-8").splitlines()]
    assert events == ["call_start", "turn", "flag", "audio_saved"]
