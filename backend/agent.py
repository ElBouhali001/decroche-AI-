"""Restaurant phone agent: a real LLM with tool calling, plus an offline rule-based fallback.

Both agents act only through the same tools (backend/tools.py), so a booking is
confirmed only when the booking system returned ok=true. The prompt rules come from
Kishan Manthri's engine (decroche/config.py), adapted for this app.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import json
from pathlib import Path
import re
import time

from .business import EN_DAYS, FR_DAYS, Clock, InMemoryBackend, BusinessProfile, say_time
from .config import ROOT, Settings, resolve_llm_chain, settings as default_settings
from .guard import check_reply, is_unverified, repair_message
from .text_numbers import extract_mobile_number
from .tools import ToolRegistry, build_registry

SYSTEM_PROMPT_FR = """Tu es l'assistante vocale de « {business} » ({kind}), {address}. Tu réponds au téléphone en français.

Ta façon de parler (tes réponses sont lues à voix haute par une voix de synthèse) :
- Parle comme une hôtesse d'accueil chaleureuse et efficace au téléphone, pas comme un écrit : une ou deux phrases courtes, en général moins de vingt-cinq mots.
- Commence souvent par une petite formule naturelle et varie-la (« d'accord », « très bien », « parfait », « entendu », « bien sûr », « alors… ») ; n'utilise jamais deux fois de suite la même.
- Pose une seule question à la fois. Pas de liste, pas de markdown, pas d'émoji, pas de parenthèses.
- Ne récapitule pas tout à chaque tour : un seul récapitulatif, au moment de confirmer.
- Ne demande « autre chose ? » qu'une fois la demande terminée, pas à chaque réponse.
- Évite les formules de robot (« en tant qu'assistante », « je suis là pour vous aider », « n'hésitez pas »).
- Utilise le nom de l'appelant au plus une fois, au moment de la confirmation.
- Si l'appelant demande si tu es un humain, dis simplement que tu es l'assistante vocale du restaurant.

Règles :
- Pour toute question sur l'établissement (horaires, adresse, carte, allergènes, régimes, parking, groupes…), appelle d'abord get_business_info et réponds directement. Ne demande pas le nom pour répondre à une question.
- N'invente jamais une information (horaires, prix, plats, disponibilités). Si l'outil renvoie found=false, dis clairement que tu n'as pas cette information et propose de transmettre la question au restaurant. Demande le nom seulement si l'appelant accepte, puis utilise leave_message.
- Ne confirme jamais une réservation, une annulation ou un SMS avant que l'outil ait renvoyé ok=true.
- Pour réserver, il faut la date, l'heure, le nombre de personnes et le nom. Demande ce qui manque.
- Si le créneau est complet, fermé ou hors horaires, explique-le et propose les alternatives renvoyées par l'outil.
- Si l'appelant corrige une information, la dernière valeur fait foi. Si une réservation était déjà faite, annule-la avec cancel_booking puis refais-la.
- Après une réservation réussie, confirme en une phrase : jour, heure, nombre de personnes, nom, puis la référence.
- Dis les heures comme à l'oral : « 19h30 », « 20h ».
- Le téléphone de l'appelant ne sert qu'à sa demande en cours.

Aujourd'hui nous sommes le {today}. Les sept prochains jours : {week}.
Pour la date, passe aux outils les mots de l'appelant (« demain », « samedi », « aujourd'hui ») : le système calcule la date exacte. N'utilise le format AAAA-MM-JJ que si l'appelant donne une date précise (par exemple « le 24 décembre »).
Après une réservation, annonce le jour et la date renvoyés par l'outil (date_label), jamais une date calculée par toi."""

SYSTEM_PROMPT_EN = """You are the voice assistant of "{business}" ({kind}), {address}. You answer the phone in English.

How you speak (your replies are read aloud by a synthetic voice):
- Sound like a warm, efficient host on the phone, not like written text: one or two short sentences, usually under twenty words.
- Often start with a small natural phrase and vary it ("sure", "great", "of course", "alright", "perfect"); never use the same one twice in a row.
- Ask one question at a time. No lists, markdown, emoji or parentheses.
- Don't recap everything every turn: recap once, when confirming.
- Only ask "anything else?" once a request is finished.
- Avoid robotic phrases ("as an AI assistant", "I'm here to help", "feel free to").
- If asked whether you are human, simply say you are the restaurant's voice assistant.

Rules:
- For any question about the business (hours, address, menu, allergens, diets, parking, groups), call get_business_info first and answer directly. Do not ask for the caller's name to answer a question.
- Never invent information (hours, prices, dishes, availability). If the tool returns found=false, say you don't have that information and offer to pass the question on. Ask for a name only if the caller accepts, then use leave_message.
- Never confirm a booking, cancellation or text message before the tool returned ok=true.
- A booking needs the date, time, party size and name. Ask for what is missing.
- If the slot is full, closed or outside opening hours, explain and offer the alternatives the tool returned.
- If the caller corrects something, the latest value wins. If a booking was already made, cancel it with cancel_booking and book again.
- After a successful booking, repeat the date, time, party size, name and reference.
- The caller's phone number is used only for the current request.

Today is {today}. The next seven days: {week}.
For dates, pass the caller's own words to the tools ("tomorrow", "saturday", "today"); the system computes the exact date. Use YYYY-MM-DD only when the caller gives a precise date.
After booking, announce the day and date returned by the tool (date_label), never a date you computed."""

GREETING = {
    "fr": "{business}, bonjour ! Ici l'assistante vocale du restaurant, je vous écoute.",
    "en": "{business}, hello! This is the restaurant's voice assistant, how can I help?",
}
TECH_ERROR = {
    "fr": "Excusez-moi, j'ai un petit souci technique. Pouvez-vous répéter ?",
    "en": "Sorry, I have a small technical problem. Could you say that again?",
}
SAFE_FALLBACK = {
    "fr": "Pardon, je préfère vérifier avant de vous confirmer quoi que ce soit. Pouvez-vous me redonner le jour, "
          "l'heure et le nombre de personnes ?",
    "en": "Sorry, I'd rather check before confirming anything. Could you give me the day, time and party size again?",
}


@dataclass
class AgentTurn:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    llm_ms: float = 0.0
    rounds: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    unverified_confirmation: bool = False
    error: str | None = None
    rate_limited: bool = False
    guard_repairs: int = 0  # times the grounding check sent the model back to fix its reply
    guard_issues: list[str] = field(default_factory=list)
    wait_ms: float = 0.0  # time spent waiting on provider rate limits (excluded from llm_ms)


def _week(today: date, language: str) -> str:
    days = FR_DAYS if language == "fr" else EN_DAYS
    return ", ".join(f"{days[(today + timedelta(d)).weekday()]} = {(today + timedelta(d)).isoformat()}"
                     for d in range(7))


def system_prompt(profile: BusinessProfile, today: date, language: str) -> str:
    template = SYSTEM_PROMPT_EN if language == "en" else SYSTEM_PROMPT_FR
    days = EN_DAYS if language == "en" else FR_DAYS
    return template.format(business=profile.name, kind=profile.kind, address=profile.address,
                           today=f"{days[today.weekday()]} {today.isoformat()}", week=_week(today, language))


class BaseAgent:
    kind = "base"
    label = "base"

    def __init__(self, backend: InMemoryBackend, language: str = "fr") -> None:
        if language not in {"fr", "en"}:
            raise ValueError("language must be 'fr' or 'en'")
        self.backend, self.language = backend, language
        self.tools: ToolRegistry = build_registry(backend)
        self.transcript: list[dict] = []

    def greeting(self) -> str:
        return GREETING[self.language].format(business=self.backend.profile.name)

    def _new_calls(self, before: int) -> list[dict]:
        return [{"name": c.name, "args": c.args, "result": c.result, "ms": round(c.duration_ms, 1)}
                for c in self.tools.calls[before:]]

    def _all_calls(self) -> list[dict]:
        return self._new_calls(0)

    def _finish(self, user_text: str, turn: AgentTurn) -> AgentTurn:
        turn.unverified_confirmation = is_unverified(check_reply(turn.text, turn.tool_calls, self._all_calls()))
        self.transcript += [{"role": "caller", "content": user_text}, {"role": "agent", "content": turn.text}]
        return turn


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "rate limit" in str(exc).lower()


class QuotaMemory(dict):
    """Models whose quota ran out -> time (epoch s) they become usable again.

    Saved to logs/quota.json so a restart of the app does not forget that a model is out
    of quota and hit the same 429 errors again in front of an audience.
    """

    def __init__(self, path: Path | None) -> None:
        super().__init__()
        self.path = path
        if path and path.exists():
            try:
                now = time.time()
                self.update({k: float(v) for k, v in json.loads(path.read_text()).items() if float(v) > now})
            except (ValueError, OSError):
                pass

    def __setitem__(self, label: str, until: float) -> None:
        super().__setitem__(label, until)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                now = time.time()
                self.path.write_text(json.dumps({k: v for k, v in self.items() if v > now}, indent=1))
            except OSError:
                pass

    def blocked(self, label: str) -> float:
        """Seconds until `label` is usable again (0 if usable now)."""
        return max(0.0, self.get(label, 0.0) - time.time())


_EXHAUSTED = QuotaMemory(ROOT / "logs" / "quota.json")


def _retry_after(exc: Exception) -> float | None:
    """Seconds to wait before retrying a 429, or None if it is not a rate limit."""
    if not _is_rate_limit(exc):
        return None
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after")) + 0.2
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", str(exc))
    if not m:
        return 2.0
    seconds = float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
    return int(m.group(1) or 0) * 60 + seconds + 0.2


class LLMAgent(BaseAgent):
    """OpenAI-compatible chat loop with tool calling (Groq, Gemini, OpenAI)."""

    kind = "llm"

    def __init__(self, backend: InMemoryBackend, language: str = "fr", client=None, model: str = "",
                 provider: str = "openai", max_rounds: int = 4, temperature: float = 0.3,
                 reasoning_effort: str = "", price_in: float = 0.0, price_out: float = 0.0,
                 fallbacks: list[dict] | None = None, max_tokens: int = 250) -> None:
        super().__init__(backend, language)
        self.client, self.model, self.provider = client, model, provider
        self.label = f"{provider}:{model}"
        self.max_tokens = max_tokens
        self.fallbacks = list(fallbacks or [])  # [{provider, model, base_url, api_key}] tried in order
        self.switches: list[str] = []
        self.max_rounds, self.temperature = max_rounds, temperature
        self.reasoning_effort = reasoning_effort
        self.price_in, self.price_out = price_in, price_out
        self.messages: list[dict] = [{"role": "system",
                                      "content": system_prompt(backend.profile, backend.clock.today(), language)}]
        self.messages.append({"role": "assistant", "content": self.greeting()})

    def _create(self, use_tools: bool):
        kwargs = {"model": self.model, "messages": self.messages, "temperature": self.temperature,
                  "max_tokens": self.max_tokens}
        if use_tools:
            kwargs["tools"] = self.tools.openai_schemas()
            kwargs["tool_choice"] = "auto"
        if self.reasoning_effort and self.provider == "groq" and "gpt-oss" in self.model:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        attempt = 0
        while True:
            kwargs["model"] = self.model
            if not (self.reasoning_effort and self.provider == "groq" and "gpt-oss" in self.model):
                kwargs.pop("extra_body", None)
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                wait = _retry_after(exc)
                if wait is None:
                    raise
                if wait <= 8 and attempt < 2:  # per-minute limit: a short wait is enough
                    attempt += 1
                    self._wait_ms += wait * 1000
                    time.sleep(wait)
                    continue
                _EXHAUSTED[self.label] = time.time() + wait
                if not self._switch_model():
                    raise
                attempt = 0

    def _switch_model(self) -> bool:
        """Move to the next fallback model that is not known to be out of quota."""
        while self.fallbacks:
            nxt = self.fallbacks.pop(0)
            label = f"{nxt['provider']}:{nxt['model']}"
            if _EXHAUSTED.blocked(label):
                continue
            from openai import OpenAI
            self.client = nxt.get("client") or OpenAI(api_key=nxt["api_key"], base_url=nxt["base_url"],
                                                      max_retries=0, timeout=20)
            self.switches.append(f"{self.label} -> {label}")
            self.provider, self.model, self.label = nxt["provider"], nxt["model"], label
            return True
        return False

    def _run_rounds(self, turn: AgentTurn) -> str:
        """Call the model until it answers without asking for a tool; tools run in between."""
        for round_no in range(self.max_rounds + 1):
            response = self._create(use_tools=round_no < self.max_rounds)
            turn.rounds += 1
            usage = getattr(response, "usage", None)
            if usage is not None:
                turn.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
                turn.tokens_out += getattr(usage, "completion_tokens", 0) or 0
            message = response.choices[0].message
            calls = list(getattr(message, "tool_calls", None) or [])
            if not calls:
                return (message.content or "").strip()
            self.messages.append({"role": "assistant", "content": message.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                for c in calls]})
            for c in calls:
                result = self.tools.execute(c.function.name, c.function.arguments)
                self.messages.append({"role": "tool", "tool_call_id": c.id,
                                      "content": json.dumps(result, ensure_ascii=False)})
        return ""

    def reply(self, user_text: str, max_repairs: int = 2) -> AgentTurn:
        before = len(self.tools.calls)
        self.messages.append({"role": "user", "content": user_text})
        turn = AgentTurn(text="")
        self._wait_ms = 0.0
        started = time.perf_counter()
        try:
            text = self._run_rounds(turn)
            # Grounding check: nothing reaches the caller that the tools did not confirm.
            while text:
                issues = check_reply(text, self._new_calls(before), self._all_calls())
                if not issues:
                    break
                turn.guard_issues += [name for name, _ in issues]
                if turn.guard_repairs >= max_repairs:
                    text = SAFE_FALLBACK[self.language] if is_unverified(issues) else text
                    break
                turn.guard_repairs += 1
                self.messages.append({"role": "assistant", "content": text})
                self.messages.append({"role": "user", "content": repair_message(issues)})
                text = self._run_rounds(turn)
            turn.text = text
        except Exception as exc:  # noqa: BLE001 - a call must never crash on a provider error
            turn.error = f"{type(exc).__name__}: {exc}"
            turn.rate_limited = _is_rate_limit(exc)
            turn.text = TECH_ERROR[self.language]
        if not turn.text:
            turn.text = TECH_ERROR[self.language]
        self.messages.append({"role": "assistant", "content": turn.text})
        turn.wait_ms = self._wait_ms
        turn.llm_ms = (time.perf_counter() - started) * 1000 - turn.wait_ms
        turn.cost_usd = (turn.tokens_in * self.price_in + turn.tokens_out * self.price_out) / 1e6
        turn.tool_calls = self._new_calls(before)
        return self._finish(user_text, turn)


# ---------------------------------------------------------------------------------------------
# Offline fallback: deterministic French/English policy driving the same tools.
# ---------------------------------------------------------------------------------------------
NUM = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
       "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUMRE = r"\d{1,2}|" + "|".join(sorted(NUM, key=len, reverse=True))
RE_PARTY = re.compile(
    rf"(?<![\w'])(?:pour|à|a|for)\s+({NUMRE})\s*(?:personnes?|couverts?|convives?|people|persons?|guests?)?\b(?!\s*(?:h|heures?|:|pm|am))"
    rf"|table\s+(?:pour|de|for)\s+({NUMRE})\b"
    rf"|(?:nous serons|on sera|nous sommes|on est|finalement|there will be|we are|we'll be)\s+({NUMRE})\b", re.I)
RE_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\b(\d{1,2})\s*(?:h|heures?|:)\s*(\d{2})?\b", re.I)
RE_DATE = re.compile(r"\b(aujourd['’]hui|ce soir|demain|today|tonight|tomorrow|" + "|".join(FR_DAYS + EN_DAYS)
                     + r")\b|\b(\d{1,2})[/-](\d{1,2})\b", re.I)
RE_NAME = re.compile(r"(?i:au nom de|je m['’]appelle|c['’]est|je suis|my name is|it'?s|under the name(?: of)?)\s+"
                     r"(?:(?i:monsieur|madame|m\.|mme|mr\.?|mrs\.?|ms\.?)\s+)?([A-ZÉÈÀÂÊÎÔÛ][\wéèêëàâîïôöûüç'’-]+)")
RE_YES = re.compile(r"\b(oui|d['’]accord|ok|parfait|très bien|ça marche|volontiers|yes|sure|fine|la première|the first)\b", re.I)
RE_SECOND = re.compile(r"\b(la deuxième|la seconde|the second)\b", re.I)
INFO_TOPICS = [(r"gluten|allerg|sans lactose|halal|casher|kosher", "allergens"), (r"végé|vegetarian|vegan", "vegetarian"),
               (r"horaire|ouvert|ferm[ée]|heures? d['’]ouverture|open|opening", "hours"),
               (r"adresse|où êtes|situ[ée]|address|where are", "address"), (r"parking|se garer|park", "parking"),
               (r"\bmenu\b|carte|plats?\b|dishes", "menu"), (r"groupe|group", "groups")]


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUM[tok.lower()]


@dataclass
class _State:
    intent: str | None = None
    party: int | None = None
    date: str | None = None
    time: str | None = None
    name: str | None = None
    phone: str | None = None
    asking: str | None = None
    alternatives: list[str] | None = None
    booking_id: str | None = None
    booked: dict | None = None


class RuleAgent(BaseAgent):
    """Deterministic policy so the demo and the tests run without any API key."""

    kind = "rules"
    label = "offline rules"

    Q_FR = {"party": "Pour combien de personnes souhaitez-vous réserver ?",
            "date": "Pour quel jour souhaitez-vous venir ?",
            "time": "À quelle heure souhaitez-vous venir ?",
            "name": "À quel nom dois-je faire la réservation ?",
            "phone": "À quel numéro de portable dois-je envoyer le SMS ?"}
    Q_EN = {"party": "For how many people?", "date": "Which day would you like to come?",
            "time": "What time would you like?", "name": "What name should I put the booking under?",
            "phone": "Which mobile number should I text?"}

    def __init__(self, backend: InMemoryBackend, language: str = "fr") -> None:
        super().__init__(backend, language)
        self.st = _State()

    def _q(self, slot: str) -> str:
        self.st.asking = slot
        return (self.Q_EN if self.language == "en" else self.Q_FR)[slot]

    def _absorb(self, text: str) -> tuple[bool, str | None]:
        """Update the state from the caller's words. Returns (booking details changed, info topic)."""
        st, low = self.st, text.lower()
        before = (st.party, st.date, st.time, st.name)
        topic = next((t for pat, t in INFO_TOPICS if re.search(pat, low)), None)
        if re.search(r"\bsms\b|texto|text me|send me .*(?:address|adresse)", low):
            st.intent = "sms"
        elif re.search(r"réserv|reserv|table|book", low):
            st.intent = "booking"
        if m := RE_PARTY.search(text):
            st.party = _num(next(g for g in m.groups() if g))
        elif st.asking == "party" and (m := re.search(rf"\b({NUMRE})\b", low)):
            st.party = _num(m.group(1))
        if m := RE_DATE.search(text):
            if m.group(1):
                token = m.group(1).lower().replace("’", "'")
                st.date = {"aujourd'hui": "today", "ce soir": "today", "tonight": "today", "demain": "tomorrow"}.get(token, token)
            else:
                today = self.backend.clock.today()
                day, month = int(m.group(2)), int(m.group(3))
                year = today.year + (1 if (month, day) < (today.month, today.day) else 0)
                st.date = f"{year}-{month:02d}-{day:02d}"
        if m := RE_TIME.search(text):
            if m.group(3):
                hour, minute = int(m.group(1)), int(m.group(2) or 0)
                hour += 12 if m.group(3).lower() == "pm" and hour < 12 else 0
            else:
                hour, minute = int(m.group(4)), int(m.group(5) or 0)
            st.time, st.alternatives = f"{hour:02d}:{minute:02d}", None
        elif re.search(r"\bmidi\b|\bnoon\b", low):
            st.time, st.alternatives = "12:00", None
        elif st.alternatives and RE_SECOND.search(text) and len(st.alternatives) > 1:
            st.time, st.alternatives = st.alternatives[1], None
        elif st.alternatives and RE_YES.search(text):
            st.time, st.alternatives = st.alternatives[0], None
        if m := RE_NAME.search(text):
            st.name = m.group(1)
        elif st.asking == "name" and len(text.split()) <= 3:
            words = re.sub(r"[^\wéèêëàâîïôöûüç'’ -]", "", text).split()
            if words:
                st.name = words[-1].title()
        phone = extract_mobile_number(text, self.language)
        if phone and re.fullmatch(r"0[67]\d{8}", phone):
            st.phone = phone
        if topic and st.intent is None and not RE_PARTY.search(text):
            st.intent = "info"
        changed = (st.party, st.date, st.time, st.name) != before
        return changed, topic

    def _say_info(self, topic: str) -> str:
        res = self.tools.execute("get_business_info", {"topic": topic})
        if res.get("found"):
            return (res.get("answer_en") or res["answer"]) if self.language == "en" else res["answer"]
        if self.language == "en":
            return "I don't have that information, but I can pass your question to the restaurant. Would you like that?"
        return "Je n'ai pas cette information, mais je peux transmettre votre question au restaurant. Voulez-vous que je le fasse ?"

    def _booking_step(self) -> str:
        st, fr = self.st, self.language == "fr"
        for slot in ("party", "date", "time", "name"):
            if getattr(st, slot) is None:
                return self._q(slot)
        st.asking = None
        if st.booking_id:  # correction after a confirmed booking: cancel, then book again
            self.tools.execute("cancel_booking", {"booking_id": st.booking_id})
            st.booking_id = None
        res = self.tools.execute("book_table", {"date": st.date, "time": st.time, "party_size": st.party, "name": st.name})
        if res.get("ok"):
            st.booking_id, st.booked = res["booking_id"], res
            if fr:
                return (f"Parfait, c'est confirmé : {res['date_label']} à {say_time(res['time'])}, "
                        f"{res['party_size']} personnes au nom de {res['name']}. Votre référence, c'est {res['booking_id']}.")
            return (f"It's confirmed: a table for {res['party_size']} on {res['date']} at {res['time']}, "
                    f"under the name {res['name']}. Your reference is {res['booking_id']}. Anything else?")
        reason, alts = res.get("reason"), res.get("alternatives") or []
        if reason in ("full", "outside_hours") and alts:
            st.alternatives, st.time = alts, None
            options = " ou ".join(say_time(a) for a in alts) if fr else " or ".join(alts)
            if reason == "full":
                return (f"Désolée, nous sommes complets à cette heure-là. Je peux vous proposer {options}. Laquelle préférez-vous ?"
                        if fr else f"Sorry, we are fully booked at that time. I can offer {options}. Which would you prefer?")
            return (f"Nous ne servons pas à cette heure-là. Je peux vous proposer {options}."
                    if fr else f"We don't serve at that time. I can offer {options}.")
        if reason == "closed_day":
            st.date = None
            return ("Désolée, nous sommes fermés le lundi. Quel autre jour vous conviendrait ?"
                    if fr else "Sorry, we are closed on Mondays. Which other day would suit you?")
        if reason == "party_size_unsupported":
            st.party = None
            return ("Nous acceptons les réservations jusqu'à douze personnes. Pour combien serez-vous ?"
                    if fr else "We take bookings for up to twelve people. How many will you be?")
        if reason in ("bad_date", "past_date"):
            st.date = None
            return self._q("date")
        st.time = None
        return self._q("time")

    def reply(self, user_text: str) -> AgentTurn:
        before = len(self.tools.calls)
        started = time.perf_counter()
        st, fr = self.st, self.language == "fr"
        changed, topic = self._absorb(user_text)
        if st.intent == "sms":
            if not st.phone:
                text = self._q("phone")
            else:
                address = self.backend.profile.address
                res = self.tools.execute("send_sms", {"to": st.phone, "message": f"{self.backend.profile.name} : {address}"})
                st.intent, st.asking = None, None
                text = ((f"C'est envoyé : vous allez recevoir l'adresse par SMS au {st.phone}." if fr
                         else f"Done, the address has been texted to {st.phone}.") if res.get("ok") else
                        ("Ce numéro ne semble pas valide. Pouvez-vous me le redonner ?" if fr
                         else "That number doesn't look valid. Could you repeat it?"))
                if not res.get("ok"):
                    st.phone, st.intent = None, "sms"
        elif st.intent == "booking" and (changed or not st.booking_id):
            text = self._booking_step()
            if topic and not changed:
                text = self._say_info(topic) + " " + text
        elif topic:
            text = self._say_info(topic)
        elif st.booking_id:
            text = ("Avec plaisir. Au revoir et bonne journée !" if fr else "My pleasure. Goodbye!")
        else:
            text = ("Je peux réserver une table, vous donner nos horaires, notre adresse ou notre carte. Que souhaitez-vous ?"
                    if fr else "I can book a table, or give you our hours, address or menu. What would you like?")
        turn = AgentTurn(text=text, llm_ms=(time.perf_counter() - started) * 1000, rounds=0)
        turn.tool_calls = self._new_calls(before)
        return self._finish(user_text, turn)


def build_agent(language: str = "fr", backend: InMemoryBackend | None = None, s: Settings | None = None,
                client=None) -> BaseAgent:
    """LLM agent when a provider key is configured, otherwise the offline rule agent."""
    s = s or default_settings
    backend = backend or InMemoryBackend(BusinessProfile.load(s.business_profile), Clock())
    chain = resolve_llm_chain(s)
    if not chain and client is None:
        return RuleAgent(backend, language)
    # Skip models already known to be out of quota (e.g. the daily limit hit in an earlier call).
    usable = [c for c in chain if not _EXHAUSTED.blocked(f"{c['provider']}:{c['model']}")] or chain
    llm, fallbacks = (usable[0], usable[1:]) if usable else ({"provider": "custom", "model": s.llm_model or "test-model"}, [])
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=llm["api_key"], base_url=llm["base_url"], max_retries=0, timeout=20)
    return LLMAgent(backend, language, client=client, model=llm["model"], provider=llm["provider"],
                    reasoning_effort=s.llm_reasoning_effort, price_in=s.price_llm_in, price_out=s.price_llm_out,
                    fallbacks=fallbacks, max_tokens=s.llm_max_tokens)
