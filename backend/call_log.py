"""Local log of test calls, flagged answers and (optionally) caller audio.

Everything goes under logs/ (git-ignored):
- logs/calls/<call_id>.jsonl   one line per event: call start, each turn, each flag
- logs/flagged/<call_id>_t<n>.yaml   a draft scenario for every answer flagged as wrong;
  fill in `expect`, move it to scenarios/, and the failure becomes a regression test
- logs/audio/<call_id>_t<n>.wav + logs/audio/metadata.csv   only when audio saving is on;
  same columns as dataset/metadata.csv, so after correcting `transcription` the rows can
  feed training/finetune_whisper.py

Voices are personal data: only record people who agreed, and keep logs/ out of git.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import secrets
import wave

import yaml

from .config import ROOT

LOG_DIR = ROOT / "logs"
METADATA_COLUMNS = ["audio_id", "audio_file", "transcription", "language", "language_name", "dataset_name",
                    "dataset_source", "dataset_license", "speaker_id", "accent", "gender", "duration_seconds",
                    "sample_rate", "channels", "audio_format", "recording_type", "scenario", "split",
                    "quality_status", "entity_phone", "entity_name", "entity_city"]


class CallLogger:
    def __init__(self, language: str, agent_label: str, voice: str = "", business: str = "",
                 root: Path | None = None) -> None:
        self.root = Path(root or LOG_DIR)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.call_id = f"{stamp}-{secrets.token_hex(2)}"
        self.language = language
        self.path = self.root / "calls" / f"{self.call_id}.jsonl"
        self.turns: list[dict] = []
        self._write({"event": "call_start", "language": language, "agent": agent_label, "voice": voice,
                     "business": business})

    def _write(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time": datetime.now().isoformat(timespec="seconds"), "call_id": self.call_id, **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def log_turn(self, turn: dict, source: str) -> int:
        index = len(self.turns) + 1
        record = {"event": "turn", "turn": index, "source": source, **turn}
        self.turns.append(record)
        self._write(record)
        return index

    def flag(self, turn_index: int, comment: str = "") -> Path:
        """Mark a turn as a wrong answer and write a draft scenario that replays the call up to it."""
        self._write({"event": "flag", "turn": turn_index, "comment": comment})
        played = self.turns[:turn_index]
        draft = {
            "id": f"flagged_{self.call_id}_t{turn_index}".replace("-", "_"),
            "description": f"Flagged during a test call. {comment}".strip(),
            "turns": [{"say": t["caller"]} for t in played],
            "observed": {"agent_said": played[-1]["agent"] if played else "",
                         "tools": [c["name"] for c in played[-1].get("tools", [])] if played else []},
            "expect": {"TODO": "write what the agent should have done (tool, args, say_any), then move to scenarios/"},
        }
        target = self.root / "flagged" / f"{self.call_id}_t{turn_index}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(draft, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return target

    def save_audio(self, turn_index: int, wav_bytes: bytes, transcription: str) -> Path:
        """Keep the caller's recording with Whisper's transcript, marked for human review."""
        audio_dir = self.root / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_id = f"{self.call_id}_t{turn_index}"
        path = audio_dir / f"{audio_id}.wav"
        path.write_bytes(wav_bytes)
        sample_rate = channels = duration = ""
        try:
            with wave.open(str(path)) as w:
                sample_rate, channels = w.getframerate(), w.getnchannels()
                duration = round(w.getnframes() / float(sample_rate), 2)
        except (wave.Error, EOFError):
            pass
        meta = audio_dir / "metadata.csv"
        new = not meta.exists()
        with meta.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=METADATA_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({
                "audio_id": audio_id, "audio_file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "transcription": transcription, "language": self.language,
                "language_name": "French" if self.language == "fr" else "English",
                "dataset_name": "Décroche test calls", "dataset_source": "dashboard recording",
                "dataset_license": "internal, speaker consent given", "speaker_id": "", "duration_seconds": duration,
                "sample_rate": sample_rate, "channels": channels, "audio_format": "wav", "recording_type": "human",
                "scenario": "dashboard", "split": "", "quality_status": "needs_review",
            })
        self._write({"event": "audio_saved", "turn": turn_index, "file": str(path)})
        return path
