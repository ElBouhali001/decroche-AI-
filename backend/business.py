"""Business profile and in-memory booking backend.

Adapted from Kishan Manthri's engine (decroche/business.py in the team repo): slot
checks, closed days, full-slot alternatives and French date/time parsing. Added here:
business profiles loaded from JSON (so a plumber or a shop only needs a new file),
cancel_booking for mid-call changes, and leave_message so the agent can pass a
question to the business instead of inventing an answer.

Everything is synthetic: no real personal data, no real calendar or SMS gateway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "businesses" / "le_petit_bistrot.json"

FR_DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
EN_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
FR_MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
             "septembre", "octobre", "novembre", "décembre"]


class Clock:
    """Today's date, fixed in tests and scenarios so 'demain' is reproducible."""

    def __init__(self, fixed: date | None = None) -> None:
        self.fixed = fixed

    def today(self) -> date:
        return self.fixed or date.today()


def normalise_time(raw) -> str | None:
    """'20h', '19h30', '19:30', '7:30 pm', 'midi' -> 'HH:MM'."""
    s = str(raw).strip().lower().replace(" ", "")
    if s in ("midi", "noon"):
        return "12:00"
    m = re.fullmatch(r"(\d{1,2})(?:[h:](\d{2})?)?(am|pm)?", s.rstrip(":"))
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3) == "pm" and hour < 12:
        hour += 12
    if m.group(3) == "am" and hour == 12:
        hour = 0
    return f"{hour:02d}:{minute:02d}" if hour < 24 and minute < 60 else None


def resolve_date(token, today: date) -> date | None:
    """ISO date, 'demain', 'aujourd'hui', or a weekday name (next occurrence)."""
    s = str(token).strip().lower().replace("’", "'")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            return date.fromisoformat(s)
        except ValueError:
            return None
    if s in ("today", "aujourd'hui", "ce soir", "tonight"):
        return today
    if s in ("tomorrow", "demain"):
        return today + timedelta(days=1)
    for days in (FR_DAYS, EN_DAYS):
        if s in days:
            return today + timedelta(days=(days.index(s) - today.weekday()) % 7 or 7)
    return None


def date_label(d: date) -> str:
    return f"{FR_DAYS[d.weekday()]} {d.day}{'er' if d.day == 1 else ''} {FR_MONTHS[d.month - 1]}"


def say_time(hhmm: str) -> str:
    hour, minute = hhmm.split(":")
    return f"{int(hour)}h" + (minute if minute != "00" else "")


@dataclass
class BusinessProfile:
    name: str
    kind: str
    address: str
    slots: list[str]
    closed_days: list[int]
    seats_per_slot: int
    max_party: int
    info: dict[str, str]
    info_en: dict[str, str] = field(default_factory=dict)
    full_slots: list[tuple[int, str]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PROFILE) -> "BusinessProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["full_slots"] = [tuple(x) for x in data.get("full_slots", [])]
        return cls(**data)


class InMemoryBackend:
    """Stands in for the professional's calendar, booking and SMS APIs."""

    def __init__(self, profile: BusinessProfile | None = None, clock: Clock | None = None) -> None:
        self.profile = profile or BusinessProfile.load()
        self.clock = clock or Clock()
        self.bookings: list[dict] = []
        self.appointments: list[dict] = []
        self.sms_outbox: list[dict] = []
        self.messages: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _used(self, d: date, t: str) -> int:
        if (d.weekday(), t) in self.profile.full_slots:
            return self.profile.seats_per_slot
        return sum(b["party_size"] for b in self.active_bookings()
                   if b["date"] == d.isoformat() and b["time"] == t)

    def _alternatives(self, d: date, t: str, n: int) -> list[str]:
        def minutes(x: str) -> int:
            return int(x[:2]) * 60 + int(x[3:])
        free = [s for s in self.profile.slots if s != t and self._used(d, s) + n <= self.profile.seats_per_slot]
        return sorted(sorted(free, key=lambda s: abs(minutes(s) - minutes(t)))[:2])

    def _validate(self, date_raw, time_raw, party: int | None = None):
        d = resolve_date(date_raw, self.clock.today())
        if d is None:
            return None, None, {"ok": False, "reason": "bad_date"}
        if d < self.clock.today():
            return None, None, {"ok": False, "reason": "past_date"}
        t = normalise_time(time_raw)
        if t is None:
            return None, None, {"ok": False, "reason": "bad_time"}
        if d.weekday() in self.profile.closed_days:
            return None, None, {"ok": False, "reason": "closed_day", "closed_on": FR_DAYS[d.weekday()]}
        if t not in self.profile.slots:
            return None, None, {"ok": False, "reason": "outside_hours",
                                "alternatives": self._alternatives(d, t, party or 1)}
        return d, t, None

    def active_bookings(self) -> list[dict]:
        return [b for b in self.bookings if b["status"] == "confirmed"]

    # ------------------------------------------------------------------ tools
    def check_availability(self, date: str, time: str, party_size: int) -> dict:
        n = int(party_size)
        d, t, err = self._validate(date, time, n)
        if err:
            return err
        if self._used(d, t) + n > self.profile.seats_per_slot:
            return {"ok": True, "available": False, "alternatives": self._alternatives(d, t, n)}
        return {"ok": True, "available": True, "date": d.isoformat(), "date_label": date_label(d), "time": t}

    def book_table(self, date: str, time: str, party_size: int, name: str) -> dict:
        n = int(party_size)
        if not 1 <= n <= self.profile.max_party:
            return {"ok": False, "reason": "party_size_unsupported", "max": self.profile.max_party}
        d, t, err = self._validate(date, time, n)
        if err:
            return err
        if self._used(d, t) + n > self.profile.seats_per_slot:
            return {"ok": False, "reason": "full", "alternatives": self._alternatives(d, t, n)}
        booking = {"booking_id": f"R-{len(self.bookings) + 1:04d}", "date": d.isoformat(),
                   "date_label": date_label(d), "time": t, "party_size": n,
                   "name": str(name).strip(), "status": "confirmed"}
        self.bookings.append(booking)
        return {"ok": True, **booking}

    def cancel_booking(self, booking_id: str) -> dict:
        for b in self.bookings:
            if b["booking_id"].lower() == str(booking_id).strip().lower():
                if b["status"] == "cancelled":
                    return {"ok": True, "booking_id": b["booking_id"], "already_cancelled": True}
                b["status"] = "cancelled"
                return {"ok": True, "booking_id": b["booking_id"], "status": "cancelled"}
        return {"ok": False, "reason": "unknown_booking"}

    def create_appointment(self, date: str, time: str, name: str, service: str = "") -> dict:
        d, t, err = self._validate(date, time)
        if err:
            return err
        if any(a["date"] == d.isoformat() and a["time"] == t for a in self.appointments):
            return {"ok": False, "reason": "full", "alternatives": self._alternatives(d, t, 1)}
        appt = {"appointment_id": f"A-{len(self.appointments) + 1:04d}", "date": d.isoformat(),
                "date_label": date_label(d), "time": t, "name": name, "service": service}
        self.appointments.append(appt)
        return {"ok": True, **appt}

    def send_sms(self, to: str, message: str) -> dict:
        digits = re.sub(r"[^\d+]", "", str(to))
        if not re.fullmatch(r"(?:\+33|0)[1-9]\d{8}", digits):
            return {"ok": False, "reason": "invalid_phone"}
        self.sms_outbox.append({"to": digits, "message": message})
        return {"ok": True, "to": digits}

    def get_business_info(self, topic: str) -> dict:
        key = str(topic).strip().lower()
        answer = self.profile.info.get(key)
        if answer:
            return {"ok": True, "found": True, "topic": key, "answer": answer,
                    "answer_en": self.profile.info_en.get(key)}
        return {"ok": True, "found": False, "topic": key, "known_topics": sorted(self.profile.info)}

    def leave_message(self, caller_name: str, question: str, phone: str = "") -> dict:
        note = {"message_id": f"M-{len(self.messages) + 1:04d}", "caller_name": str(caller_name).strip(),
                "question": str(question).strip(), "phone": re.sub(r"[^\d+]", "", str(phone))}
        self.messages.append(note)
        return {"ok": True, **note}
