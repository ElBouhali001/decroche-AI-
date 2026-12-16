from datetime import date

from backend.business import Clock, InMemoryBackend, normalise_time, resolve_date
from backend.tools import build_registry

MONDAY = date(2026, 11, 30)


def backend():
    return InMemoryBackend(clock=Clock(MONDAY))


def test_time_and_date_parsing():
    assert normalise_time("20h") == "20:00"
    assert normalise_time("19h30") == "19:30"
    assert normalise_time("7:30 pm") == "19:30"
    assert normalise_time("midi") == "12:00"
    assert normalise_time("nope") is None
    assert resolve_date("demain", MONDAY) == date(2026, 12, 1)
    assert resolve_date("samedi", MONDAY) == date(2026, 12, 5)
    assert resolve_date("2026-12-24", MONDAY) == date(2026, 12, 24)


def test_full_slot_closed_day_and_outside_hours():
    b = backend()
    full = b.book_table("samedi", "20:00", 2, "X")
    assert not full["ok"] and full["reason"] == "full" and full["alternatives"] == ["19:30", "20:30"]
    assert b.book_table("lundi", "20:00", 2, "X")["reason"] == "closed_day"
    assert b.book_table("demain", "15:00", 2, "X")["reason"] == "outside_hours"
    assert b.book_table("demain", "20:00", 40, "X")["reason"] == "party_size_unsupported"


def test_cancel_frees_the_seats():
    b = backend()
    first = b.book_table("demain", "20:00", 2, "Roux")
    assert b.cancel_booking(first["booking_id"])["status"] == "cancelled"
    assert b.active_bookings() == []
    assert b.cancel_booking("R-9999")["reason"] == "unknown_booking"


def test_unknown_info_is_reported_not_invented():
    res = backend().get_business_info("allergens")
    assert res["ok"] and not res["found"] and "hours" in res["known_topics"]


def test_registry_validation_idempotency_and_json_args():
    b = backend()
    r = build_registry(b)
    args = {"date": "demain", "time": "20:00", "party_size": 2, "name": "Roux"}
    first, again = r.execute("book_table", args), r.execute("book_table", args)
    assert first["ok"] and again == first and len(b.bookings) == 1
    assert r.execute("book_table", '{"date": "demain"}')["error"] == "missing_args"
    assert r.execute("book_table", "{not json")["error"] == "invalid_json_arguments"
    assert r.execute("nope", {})["error"] == "unknown_tool"
    assert r.execute("get_business_info", {"topic": "hours", "extra": 1})["found"]


def test_sms_rejects_invalid_numbers():
    b = backend()
    assert b.send_sms("06 12 34 56 78", "x")["ok"]
    assert b.send_sms("12345", "x")["reason"] == "invalid_phone"
