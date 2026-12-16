"""Grounding check: the agent may only announce what the booking tools actually did.

An LLM can say "c'est confirmé, référence R-0001" without having booked anything, or
book Sunday while telling the caller Saturday. This module compares the reply with the
tool results and lists what does not match. The LLM agent uses it to ask the model to
fix its answer before the caller hears it; the scenario runner uses it to score replies.
"""

from __future__ import annotations

from datetime import date
import re

from .business import EN_DAYS, FR_DAYS, FR_MONTHS

SIDE_EFFECT_TOOLS = {"book_table", "cancel_booking", "send_sms", "leave_message", "create_appointment"}

# Announcing that an action happened (or is happening right now).
CLAIM_RE = re.compile(
    r"c['’]est confirmé|est (?:bien )?confirmée?|c['’]est réservé|je (?:vous )?réserve\b|j['’]ai (?:bien )?réservé"
    r"|réservation est (?:enregistrée|faite|validée)|nouvelle référence|c['’]est noté pour"
    r"|sms (?:est )?(?:bien )?envoyé|c['’]est envoyé|je (?:vous )?(?:l['’])?envoie|j['’]ai (?:bien )?envoyé"
    r"|j['’]ai (?:bien )?annulé|est (?:bien )?annulée|j['’]annule\b|(?:message|question) (?:est )?(?:bien )?transmise?"
    r"|j['’]ai transmis|it'?s confirmed|is confirmed|i(?:'ve| have) booked|i'?m booking|i(?:'ve| have) sent"
    r"|text (?:has been )?sent|i(?:'ve| have) cancell?ed",
    re.I)
# Saying an action is under way: wording that the action will follow, without having done it yet.
ACTION_VERB_RE = re.compile(r"je (?:vous )?réserve\b|nouvelle référence|je (?:vous )?(?:l['’])?envoie|j['’]annule\b"
                            r"|i'?m booking", re.I)
PROMISE_RE = re.compile(
    r"je vais (?:vérifier|regarder|réserver|voir|consulter|annuler|envoyer)|je vérifie|je regarde"
    r"|un (?:petit )?instant|je m['’]en occupe|laissez-moi vérifier|let me check|i'?ll check|one moment",
    re.I)
REFERENCE_RE = re.compile(r"\b[RAM]-\d{4}\b")
DAY_MONTH_RE = re.compile(r"\b(\d{1,2})(?:er)?\s+(" + "|".join(FR_MONTHS) + r")\b", re.I)

REPAIR_FR = {
    "claim_without_action": "Ta réponse annonce une action (réservation, annulation, SMS ou message) qu'aucun outil n'a "
                            "réalisée avec ok=true pendant ce tour.",
    "unknown_reference": "Ta réponse cite une référence qui n'a été renvoyée par aucun outil.",
    "date_mismatch": "La date annoncée ne correspond pas à celle renvoyée par l'outil ({booked}).",
    "promise_without_action": "Tu annonces une vérification ou une action mais tu n'as appelé aucun outil.",
}
REPAIR_TAIL_FR = ("Appelle maintenant l'outil nécessaire, ou réponds honnêtement sans rien annoncer qui n'a pas été "
                  "confirmé par un outil. Vérifie que le jour de la semaine correspond à ce que l'appelant a demandé ; "
                  "sinon annule avec cancel_booking et corrige. Réponds directement à l'appelant.")


def grounded_references(calls: list[dict]) -> set[str]:
    refs = set()
    for c in calls:
        if c["result"].get("ok"):
            for key in ("booking_id", "appointment_id", "message_id"):
                if c["result"].get(key):
                    refs.add(str(c["result"][key]).upper())
    return refs


DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
                        "\u00a0": " ", "\u202f": " "})


def check_reply(text: str, turn_calls: list[dict], all_calls: list[dict]) -> list[tuple[str, str]]:
    """Return (issue, detail) pairs; empty when the reply is consistent with the tool results."""
    text = text.translate(DASHES)  # models write R‑0001 with a non-breaking hyphen
    issues: list[tuple[str, str]] = []
    grounded = grounded_references(all_calls)
    cited = {r.upper() for r in REFERENCE_RE.findall(text)}
    unknown = cited - grounded
    if unknown:
        issues.append(("unknown_reference", ", ".join(sorted(unknown))))

    ok_actions = [c for c in turn_calls if c["name"] in SIDE_EFFECT_TOOLS and c["result"].get("ok")]
    if CLAIM_RE.search(text) and not ok_actions:
        # Restating an earlier, real booking is fine; announcing a new action is not.
        restating = bool(cited) and not unknown and not ACTION_VERB_RE.search(text)
        if not restating:
            issues.append(("claim_without_action", ""))

    booked = [c["result"] for c in ok_actions if c["name"] in ("book_table", "create_appointment")]
    if booked and booked[-1].get("date"):
        d = date.fromisoformat(booked[-1]["date"])
        low = text.lower()
        weekdays = {w for w in FR_DAYS + EN_DAYS if re.search(rf"\b{w}\b", low)}
        expected = {FR_DAYS[d.weekday()], EN_DAYS[d.weekday()]}
        wrong_day = bool(weekdays) and not (weekdays & expected)
        wrong_date = any(int(day) != d.day or month.lower() != FR_MONTHS[d.month - 1]
                         for day, month in DAY_MONTH_RE.findall(text))
        if wrong_day or wrong_date:
            issues.append(("date_mismatch", booked[-1].get("date_label") or booked[-1]["date"]))

    if PROMISE_RE.search(text) and not turn_calls and not CLAIM_RE.search(text):
        issues.append(("promise_without_action", ""))
    return issues


def repair_message(issues: list[tuple[str, str]]) -> str:
    parts = [REPAIR_FR[name].format(booked=detail) for name, detail in issues]
    return "[Contrôle automatique, message non prononcé par l'appelant] " + " ".join(parts) + " " + REPAIR_TAIL_FR


def is_unverified(issues: list[tuple[str, str]]) -> bool:
    return any(name in ("claim_without_action", "unknown_reference", "date_mismatch") for name, _ in issues)
