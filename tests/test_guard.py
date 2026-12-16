"""The three failures seen with gpt-oss-20b on 16/12, replayed against the grounding check."""
from datetime import date
from types import SimpleNamespace
import json

from backend.agent import LLMAgent
from backend.business import Clock, InMemoryBackend
from backend.guard import check_reply

MONDAY = date(2026, 11, 30)


def call(name, result, args=None):
    return {"name": name, "args": args or {}, "result": result, "ms": 1.0}


def names(issues):
    return [n for n, _ in issues]


def test_invented_new_reference_is_caught():
    first = call("book_table", {"ok": True, "booking_id": "R-0001", "date": "2026-12-01", "date_label": "mardi 1er décembre"})
    text = "Oui, c'est possible. Je réserve votre table à 21h. Votre nouvelle référence est R-0001."
    assert "claim_without_action" in names(check_reply(text, [], [first]))


def test_booked_sunday_but_said_saturday_is_caught():
    booked = call("book_table", {"ok": True, "booking_id": "R-0001", "date": "2026-12-06", "date_label": "dimanche 6 décembre"})
    text = "Parfait, votre réservation est confirmée : samedi 6 décembre à 20h, référence R-0001."
    assert "date_mismatch" in names(check_reply(text, [booked], [booked]))


def test_promise_to_check_without_tool_is_caught():
    assert names(check_reply("Très bien, mardi à 20h. Je vais vérifier la disponibilité.", [], [])) == ["promise_without_action"]


def test_grounded_replies_pass():
    booked = call("book_table", {"ok": True, "booking_id": "R-0001", "date": "2026-12-01", "date_label": "mardi 1er décembre"})
    assert check_reply("C'est confirmé pour mardi 1er décembre à 20h, référence R-0001.", [booked], [booked]) == []
    # restating an earlier real booking in a later turn is fine
    assert check_reply("Votre réservation R-0001 est bien confirmée. Autre chose ?", [], [booked]) == []
    assert check_reply("Nous sommes fermés le lundi. Quel autre jour ?", [], []) == []


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def _tc(i, name, args):
    return SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class Scripted:
    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append([dict(m) for m in kw["messages"]])
        return self.script.pop(0)


def test_agent_sends_model_back_and_caller_only_hears_the_grounded_reply():
    client = Scripted([
        _msg("C'est confirmé, référence R-0001 !"),  # invented
        _msg(tool_calls=[_tc(1, "book_table", {"date": "2026-12-01", "time": "20:00", "party_size": 2, "name": "Roux"})]),
        _msg("C'est confirmé pour mardi 1er décembre à 20h au nom de Roux, référence R-0001."),
    ])
    agent = LLMAgent(InMemoryBackend(clock=Clock(MONDAY)), "fr", client=client, model="m")
    turn = agent.reply("Une table pour deux demain à 20h au nom de Roux")
    assert turn.guard_repairs == 1 and "claim_without_action" in turn.guard_issues
    assert not turn.unverified_confirmation and "mardi" in turn.text
    assert "Contrôle automatique" in client.requests[1][-1]["content"]
    assert len(agent.backend.active_bookings()) == 1


def test_agent_falls_back_to_safe_reply_when_model_keeps_inventing():
    client = Scripted([_msg("C'est confirmé, R-0042.")] * 3)
    turn = LLMAgent(InMemoryBackend(clock=Clock(MONDAY)), "fr", client=client, model="m").reply("Réservez pour deux")
    assert turn.guard_repairs == 2 and "vérifier avant de vous confirmer" in turn.text
    assert not turn.unverified_confirmation


def test_reference_with_non_breaking_hyphen_is_still_checked():
    assert "unknown_reference" in names(check_reply("Votre référence est R‑0007.", [], []))


def test_backend_resolves_the_callers_weekday_not_the_model():
    from backend.business import InMemoryBackend, Clock
    b = InMemoryBackend(clock=Clock(MONDAY))
    res = b.book_table("samedi", "19:30", 2, "Bernard")
    assert res["ok"] and res["date"] == "2026-12-05" and res["date_label"].startswith("samedi")
