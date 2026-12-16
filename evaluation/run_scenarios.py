"""Replay call scenarios (scenarios/*.yaml) through the agent and score them.

Text mode: the caller's turns are sent as text, so this measures the agent and its
tools (LLM quality, tool use, latency, tokens, cost), not speech recognition. The
scenario set and the success rules come from Kishan Manthri's engine.

    python -m evaluation.run_scenarios                 # uses the configured LLM (.env)
    python -m evaluation.run_scenarios --repeats 3
    python -m evaluation.run_scenarios --offline       # rule-based agent, no key needed
    python -m evaluation.run_scenarios --model openai/gpt-oss-20b --pause 10

Free tiers have per-minute and per-day quotas. Runs that hit a quota are counted
separately ("rate-limited") and left out of the quality success rate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, replace
from datetime import date
import json
from pathlib import Path
import statistics
import time

import yaml

from backend.agent import BaseAgent, LLMAgent, RuleAgent, build_agent
from backend.business import BusinessProfile, Clock, InMemoryBackend
from backend.config import ROOT, settings

FIXED_TODAY = date(2026, 11, 30)  # a Monday: "demain" = Tuesday Dec 1, "samedi" = Dec 5


@dataclass
class ScenarioResult:
    scenario: str
    agent: str
    success: bool
    checks: dict
    unverified_confirmation: bool
    errors: list[str]
    turn_ms: list[float]
    tokens_in: int
    tokens_out: int
    cost_usd: float
    rate_limited: bool = False
    wait_ms: float = 0.0
    guard_repairs: int = 0
    transcript: list[dict] = field(default_factory=list)


def load_scenarios(directory: Path = ROOT / "scenarios") -> list[dict]:
    return [yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.yaml"))]


def _match(expected: dict, *sources: dict) -> bool:
    def eq(a, b) -> bool:
        return str(a).strip().lower() == str(b).strip().lower()
    return all(any(k in s and eq(s[k], v) for s in sources) for k, v in expected.items())


def score(agent: BaseAgent, scenario: dict, calls: list[dict], errors: list[str]) -> tuple[bool, dict]:
    exp = scenario.get("expect", {})
    said = " ".join(t["content"] for t in agent.transcript if t["role"] == "agent").lower()
    ok_calls = [c for c in calls if c["result"].get("ok")]
    checks: dict[str, bool] = {}
    if "tool" in exp:
        checks["tool_called_ok"] = any(c["name"] == exp["tool"] and _match(exp.get("args", {}), c["result"], c["args"])
                                       for c in ok_calls)
    for s in exp.get("say_contains", []):
        checks[f"say:{s}"] = s.lower() in said
    if exp.get("say_any"):
        checks["say_any"] = any(s.lower() in said for s in exp["say_any"])
    for name in exp.get("forbid_tools", []):
        checks[f"forbid:{name}"] = not any(c["name"] == name for c in calls)
    if "final_bookings" in exp:
        checks["final_bookings"] = len(agent.backend.active_bookings()) == exp["final_bookings"]
    return all(checks.values()) and not errors, checks


def run_one(scenario: dict, make_agent) -> ScenarioResult:
    agent: BaseAgent = make_agent()
    calls, errors, turn_ms = [], [], []
    tokens_in = tokens_out = 0
    cost = 0.0
    unverified = rate_limited = False
    wait_ms = 0.0
    repairs = 0
    for turn in scenario["turns"]:
        started = time.perf_counter()
        result = agent.reply(turn["say"])
        turn_ms.append((time.perf_counter() - started) * 1000)
        calls += result.tool_calls
        tokens_in, tokens_out, cost = tokens_in + result.tokens_in, tokens_out + result.tokens_out, cost + result.cost_usd
        unverified |= result.unverified_confirmation
        rate_limited |= getattr(result, "rate_limited", False)
        wait_ms += getattr(result, "wait_ms", 0.0)
        repairs += getattr(result, "guard_repairs", 0)
        turn_ms[-1] -= getattr(result, "wait_ms", 0.0)
        if result.error:
            errors.append(result.error)
    success, checks = score(agent, scenario, calls, errors)
    success = success and not unverified
    return ScenarioResult(scenario["id"], agent.label, success, checks, unverified, errors, turn_ms,
                          tokens_in, tokens_out, cost, rate_limited, wait_ms, repairs, agent.transcript)


def percentile(values: list[float], p: float) -> float | None:
    vals = sorted(values)
    if not vals:
        return None
    k = (len(vals) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def summarize(results: list[ScenarioResult]) -> dict:
    clean = [r for r in results if not r.rate_limited]
    ms = [m for r in clean for m in r.turn_ms]
    return {
        "runs": len(results),
        "rate_limited_runs": len(results) - len(clean),
        "success_rate": (sum(r.success for r in clean) / len(clean)) if clean else None,
        "unverified_confirmations": sum(r.unverified_confirmation for r in clean),
        "guard_repairs": sum(r.guard_repairs for r in clean),
        "errors_excluding_rate_limits": sum(len(r.errors) for r in clean),
        "rate_limit_wait_s": sum(r.wait_ms for r in results) / 1000,
        "turn_p50_ms": percentile(ms, 50), "turn_p95_ms": percentile(ms, 95),
        "tokens_per_call": statistics.mean(r.tokens_in + r.tokens_out for r in clean) if clean else None,
        "cost_per_call_usd": statistics.mean(r.cost_usd for r in clean) if clean else None,
    }


def report(summary: dict, results: list[ScenarioResult], agent_label: str) -> str:
    def f(v, d=0):
        return "-" if v is None else f"{v:.{d}f}"
    lines = [f"# Scenario run: {agent_label}\n",
             f"Text mode (no speech recognition). Date fixed to {FIXED_TODAY.isoformat()}. "
             "Success, latency and tokens exclude runs that hit a provider quota; latency excludes quota waits. "
             f"Grounding check sent the model back to fix its reply {summary['guard_repairs']} time(s).\n",
             "| runs | rate-limited | success | unverified confirmations | other errors | turn p50 ms | turn p95 ms | tokens/call | $/call |",
             "|---|---|---|---|---|---|---|---|---|",
             f"| {summary['runs']} | {summary['rate_limited_runs']} | "
             f"{'-' if summary['success_rate'] is None else format(summary['success_rate'], '.0%')} | "
             f"{summary['unverified_confirmations']} | {summary['errors_excluding_rate_limits']} | "
             f"{f(summary['turn_p50_ms'])} | {f(summary['turn_p95_ms'])} | {f(summary['tokens_per_call'])} | "
             f"{f(summary['cost_per_call_usd'], 5)} |\n",
             "## By scenario\n", "| scenario | result | failed checks |", "|---|---|---|"]
    for r in results:
        failed = [k for k, v in r.checks.items() if not v] + (["unverified confirmation"] if r.unverified_confirmation else [])
        failed += [e[:160] for e in r.errors]
        status = "rate-limited" if r.rate_limited else ("pass" if r.success else "FAIL")
        lines.append(f"| {r.scenario} | {status} | {', '.join(failed) or '-'} |")
    lines.append("\n## Transcripts of failed runs\n")
    for r in results:
        if not r.success and not r.rate_limited:
            lines.append(f"### {r.scenario}\n")
            lines += [f"- **{t['role']}**: {t['content']}" for t in r.transcript]
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--offline", action="store_true", help="use the rule-based agent")
    ap.add_argument("--only", default="", help="comma-separated scenario ids")
    ap.add_argument("--model", default="", help="override LLM_MODEL, e.g. openai/gpt-oss-20b")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between scenarios (free-tier quotas)")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    args = ap.parse_args()

    profile = BusinessProfile.load(settings.business_profile)
    run_settings = replace(settings, llm_model=args.model) if args.model else settings

    def make_agent() -> BaseAgent:
        backend = InMemoryBackend(profile, Clock(FIXED_TODAY))
        if args.offline:
            return RuleAgent(backend, "fr")
        return build_agent("fr", backend, run_settings)

    probe = make_agent()
    if not args.offline and not isinstance(probe, LLMAgent):
        raise SystemExit("No LLM key found in .env (GROQ_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY). "
                         "Add one, or run with --offline.")
    scenarios = load_scenarios()
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in wanted]
    results = []
    daily_quota_hit = False
    for _ in range(args.repeats):
        for sc in scenarios:
            if daily_quota_hit:
                break
            r = run_one(sc, make_agent)
            results.append(r)
            if r.rate_limited and any("per day" in e for e in r.errors):
                daily_quota_hit = True
                print("Daily request quota reached: stopping the run here.")
            if args.pause:
                time.sleep(args.pause)
            mark = ("rate-limited" if r.rate_limited else "pass" if r.success
                    else "FAIL " + ", ".join(k for k, v in r.checks.items() if not v))
            print(f"{sc['id']:38s} {mark}  ({', '.join(f'{m:.0f}' for m in r.turn_ms)} ms)")
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = probe.label.replace("/", "-").replace(":", "_").replace(" ", "_")
    md = out / f"scenarios_{safe}_{stamp}.md"
    md.write_text(report(summary, results, probe.label), encoding="utf-8")
    with open(out / "scenarios_summary.csv", "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["timestamp", "agent", *summary])
        w.writerow([stamp, probe.label, *summary.values()])
    print(f"report: {md}")


if __name__ == "__main__":
    main()
