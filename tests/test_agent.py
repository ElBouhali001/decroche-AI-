from datetime import date
import json
from types import SimpleNamespace

import pytest

from backend.agent import LLMAgent, RuleAgent, build_agent
from backend.business import Clock, InMemoryBackend
from backend.config import Settings
from evaluation.run_scenarios import load_scenarios, run_one

MONDAY = date(2026, 11, 30)


def backend():
    return InMemoryBackend(clock=Clock(MONDAY))


@pytest.mark.parametrize("scenario", load_scenarios(), ids=lambda s: s["id"])
def test_offline_agent_passes_every_scenario(scenario):
    result = run_one(scenario, lambda: RuleAgent(backend(), "fr"))
    assert result.success, (result.checks, result.transcript)


def test_rule_agent_rebooks_after_correction():
    agent = RuleAgent(backend(), "fr")
    agent.reply("Une table pour deux personnes demain à 20h au nom de Garnier.")
    turn = agent.reply("Finalement plutôt 21h.")
    assert [c["name"] for c in turn.tool_calls] == ["cancel_booking", "book_table"]
    assert [b["time"] for b in agent.backend.active_bookings()] == ["21:00"]


def test_rule_agent_english_booking():
    agent = RuleAgent(backend(), "en")
    agent.reply("I'd like to book a table for 2 tomorrow at 7:30 pm")
    turn = agent.reply("My name is Alex")
    assert "confirmed" in turn.text and agent.backend.active_bookings()[0]["time"] == "19:30"


# ---------------------------------------------------------------- LLM loop with a fake client
def _msg(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def _call(i, name, args):
    return SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class FakeClient:
    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.script.pop(0)


def test_llm_agent_runs_tools_then_answers():
    client = FakeClient([
        _msg(tool_calls=[_call(1, "book_table", {"date": "2026-12-01", "time": "20:00", "party_size": 2, "name": "Roux"})]),
        _msg("C'est confirmé pour mardi à 20h au nom de Roux, référence R-0001."),
    ])
    agent = LLMAgent(backend(), "fr", client=client, model="m", provider="groq",
                     reasoning_effort="low", price_in=1.0, price_out=1.0)
    turn = agent.reply("Une table pour deux demain à 20h au nom de Roux")
    assert turn.tool_calls[0]["result"]["ok"] and not turn.unverified_confirmation
    assert turn.rounds == 2 and turn.tokens_in == 200 and turn.cost_usd > 0
    assert client.requests[0]["tools"] and "2026-12-01" in client.requests[0]["messages"][0]["content"]
    tool_msg = [m for m in agent.messages if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["booking_id"] == "R-0001"


def test_llm_agent_never_lets_an_unbacked_confirmation_through():
    client = FakeClient([_msg("C'est confirmé, à demain !")] * 3)
    turn = LLMAgent(backend(), "fr", client=client, model="m").reply("Je réserve pour deux demain")
    assert turn.guard_repairs == 2 and "confirmé" not in turn.text and not agent_bookings(turn)


def agent_bookings(turn):
    return [c for c in turn.tool_calls if c["name"] == "book_table"]


def test_llm_agent_survives_provider_error():
    class Boom:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(RuntimeError("down"))))
    turn = LLMAgent(backend(), "fr", client=Boom(), model="m").reply("Bonjour")
    assert turn.error and "souci technique" in turn.text


def test_build_agent_without_keys_is_offline(monkeypatch):
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert isinstance(build_agent("fr", backend(), Settings(llm_provider="auto")), RuleAgent)


def test_build_agent_picks_groq_when_key_present(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    from backend.config import resolve_llm
    llm = resolve_llm(Settings(llm_provider="auto", llm_model=""))
    assert llm["provider"] == "groq" and "groq.com" in llm["base_url"]


class RateLimit(Exception):
    status_code = 429


def test_short_rate_limit_is_waited_out_and_not_counted_as_latency(monkeypatch):
    import backend.agent as agent_mod
    monkeypatch.setattr(agent_mod.time, "sleep", lambda s: None)
    script = [RateLimit("Rate limit reached ... Please try again in 345ms."), _msg("Nous fermons à 23h.")]

    class Flaky:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (
            (_ for _ in ()).throw(script.pop(0)) if isinstance(script[0], Exception) else script.pop(0))))
    turn = LLMAgent(backend(), "fr", client=Flaky(), model="m").reply("Vous fermez à quelle heure ?")
    assert turn.error is None and turn.wait_ms > 500 and "23h" in turn.text


def test_daily_quota_is_reported_as_rate_limited():
    class Dead:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(
            RateLimit("Rate limit reached on requests per day (RPD). Please try again in 14m24s."))))
    turn = LLMAgent(backend(), "fr", client=Dead(), model="m").reply("Bonjour")
    assert turn.rate_limited and "souci technique" in turn.text


def test_daily_quota_switches_to_the_fallback_model(monkeypatch, tmp_path):
    import backend.agent as agent_mod
    monkeypatch.setattr(agent_mod, "_EXHAUSTED", agent_mod.QuotaMemory(tmp_path / "quota.json"))
    dead = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(
        RateLimit("Rate limit reached on requests per day (RPD). Please try again in 14m24s.")))))
    backup = FakeClient([_msg("Nous fermons à 23h.")])
    agent = LLMAgent(backend(), "fr", client=dead, model="big", provider="groq",
                     fallbacks=[{"provider": "groq", "model": "small", "client": backup}])
    turn = agent.reply("Vous fermez à quelle heure ?")
    assert turn.error is None and "23h" in turn.text
    assert agent.label == "groq:small" and agent.switches == ["groq:big -> groq:small"]
    assert backup.requests[0]["model"] == "small"
    assert agent_mod._EXHAUSTED["groq:big"] > 0


def test_chain_skips_providers_without_keys(monkeypatch):
    from backend.config import resolve_llm_chain
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chain = resolve_llm_chain(Settings(llm_provider="auto", llm_model="", llm_fallbacks="groq:openai/gpt-oss-20b,gemini"))
    assert [(c["provider"], c["model"]) for c in chain] == [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b")]


def test_quota_memory_survives_a_restart(tmp_path):
    import time as _t
    from backend.agent import QuotaMemory
    path = tmp_path / "quota.json"
    first = QuotaMemory(path)
    first["groq:openai/gpt-oss-120b"] = _t.time() + 600
    first["groq:old"] = _t.time() - 1  # already expired: not kept
    again = QuotaMemory(path)  # a new process reading the same file
    assert again.blocked("groq:openai/gpt-oss-120b") > 500 and not again.blocked("groq:old")


def test_max_tokens_is_passed_to_the_model():
    client = FakeClient([_msg("Bonjour !")])
    LLMAgent(backend(), "fr", client=client, model="m", max_tokens=180).reply("Bonjour")
    assert client.requests[0]["max_tokens"] == 180
