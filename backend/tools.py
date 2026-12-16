"""Tool registry: JSON-schema tools, argument validation, idempotency and a call log.

Adapted from Kishan Manthri's engine (decroche/tools.py). Tools never raise: errors go
back to the LLM as {"ok": False, ...} so the agent can recover in the conversation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Callable

from .business import InMemoryBackend


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., dict]
    side_effect: bool = False


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: dict
    duration_ms: float
    error: str | None = None


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, ToolSpec] = {}
        self.calls: list[ToolCallRecord] = []
        self._done: dict[str, dict] = {}

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def openai_schemas(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}}
                for t in self.tools.values()]

    def execute(self, name: str, arguments: dict | str | None) -> dict:
        start = time.perf_counter()
        error = None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                arguments = None
        args: dict[str, Any] = dict(arguments or {}) if isinstance(arguments, dict) else {}
        spec = self.tools.get(name)
        if spec is None:
            result, error = {"ok": False, "error": "unknown_tool"}, "unknown_tool"
        elif arguments is None:
            result, error = {"ok": False, "error": "invalid_json_arguments"}, "invalid_json"
        else:
            allowed = set(spec.parameters.get("properties", {}))
            args = {k: v for k, v in args.items() if k in allowed}
            missing = [k for k in spec.parameters.get("required", []) if args.get(k) in (None, "")]
            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if missing:
                result, error = {"ok": False, "error": "missing_args", "missing": missing}, "missing_args"
            elif spec.side_effect and key in self._done:
                result = self._done[key]  # a retried identical call never books twice
            else:
                try:
                    result = spec.handler(**args)
                    if spec.side_effect and result.get("ok"):
                        self._done[key] = result
                except Exception as exc:  # noqa: BLE001 - report to the LLM, never crash the call
                    result, error = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, type(exc).__name__
        self.calls.append(ToolCallRecord(name, args, result, (time.perf_counter() - start) * 1000, error))
        return result


def build_registry(backend: InMemoryBackend) -> ToolRegistry:
    r = ToolRegistry()
    date_p = {"type": "string", "description": "Les mots de l'appelant pour le jour : 'demain', 'aujourd'hui', 'samedi'... "
                                         "ou YYYY-MM-DD seulement si l'appelant a donné une date précise."}
    time_p = {"type": "string", "description": "Heure au format HH:MM, par exemple 20:00 ou 19:30."}
    r.register(ToolSpec(
        "check_availability", "Vérifie s'il reste de la place pour une table à une date et une heure.",
        {"type": "object", "properties": {"date": date_p, "time": time_p, "party_size": {"type": "integer"}},
         "required": ["date", "time", "party_size"]},
        backend.check_availability))
    r.register(ToolSpec(
        "book_table",
        "Réserve une table. À appeler seulement quand la date, l'heure, le nombre de personnes et le nom sont connus.",
        {"type": "object", "properties": {"date": date_p, "time": time_p, "party_size": {"type": "integer"},
                                          "name": {"type": "string", "description": "Nom de la réservation"}},
         "required": ["date", "time", "party_size", "name"]},
        backend.book_table, side_effect=True))
    r.register(ToolSpec(
        "cancel_booking", "Annule une réservation existante à partir de sa référence (ex: R-0001).",
        {"type": "object", "properties": {"booking_id": {"type": "string"}}, "required": ["booking_id"]},
        backend.cancel_booking, side_effect=True))
    r.register(ToolSpec(
        "send_sms", "Envoie un SMS au client (numéro français), par exemple l'adresse ou une confirmation.",
        {"type": "object", "properties": {"to": {"type": "string"}, "message": {"type": "string"}},
         "required": ["to", "message"]},
        backend.send_sms, side_effect=True))
    r.register(ToolSpec(
        "get_business_info",
        "Renvoie une information sur l'établissement. Sujets connus : " + ", ".join(sorted(backend.profile.info)) + ".",
        {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        backend.get_business_info))
    r.register(ToolSpec(
        "leave_message",
        "Transmet une question ou une demande au restaurant quand tu n'as pas la réponse.",
        {"type": "object", "properties": {"caller_name": {"type": "string"}, "question": {"type": "string"},
                                          "phone": {"type": "string"}},
         "required": ["caller_name", "question"]},
        backend.leave_message, side_effect=True))
    return r
