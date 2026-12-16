"""Décroche AI — restaurant phone agent dashboard (Streamlit).

streamlit run dashboard/app.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import hashlib
import sys
import tempfile
import time

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.agent import LLMAgent, build_agent  # noqa: E402
from backend.business import say_time  # noqa: E402
from backend.config import settings  # noqa: E402
from backend.call_log import CallLogger  # noqa: E402
from backend.voice import EDGE_VOICES, speak, warm_up  # noqa: E402

STT_PROMPT = {
    "fr": ("Appel au restaurant Le Petit Bistrot. Je voudrais réserver une table pour deux personnes "
           "demain à 20h, au nom de Dupont. Mon numéro est le 06 12 34 56 78."),
    "en": "Call to Le Petit Bistrot restaurant. I'd like a table for two tomorrow at 8 pm, under the name Smith.",
}
# Short phrases played the moment a turn starts, so the caller never hears dead air while
# speech recognition and the LLM work. Pre-generated once, then served from the voice cache.
FILLERS = {
    "fr": ["Je regarde ça.", "Un petit instant.", "Je vérifie tout de suite."],
    "en": ["Let me check.", "One moment.", "Just a second."],
}
TOOL_LABELS = {
    "fr": {"check_availability": "Disponibilité", "book_table": "Réservation", "cancel_booking": "Annulation",
           "send_sms": "SMS", "get_business_info": "Info", "leave_message": "Message", "create_appointment": "Rendez-vous"},
    "en": {"check_availability": "Availability", "book_table": "Booking", "cancel_booking": "Cancellation",
           "send_sms": "Text", "get_business_info": "Info", "leave_message": "Message", "create_appointment": "Appointment"},
}
REASONS = {
    "fr": {"full": "complet", "closed_day": "fermé", "outside_hours": "hors horaires", "invalid_phone": "numéro invalide",
           "bad_date": "date incomprise", "past_date": "date passée", "party_size_unsupported": "groupe trop grand"},
    "en": {"full": "full", "closed_day": "closed", "outside_hours": "outside hours", "invalid_phone": "invalid number",
           "bad_date": "unclear date", "past_date": "past date", "party_size_unsupported": "group too large"},
}
TRY_IT = {
    "fr": [("Réserver", "« Une table pour quatre demain à 20h »"),
           ("Se corriger", "« Non plutôt 19h30, et nous serons trois »"),
           ("Créneau complet", "« Samedi à 20h » : l'agent propose une autre heure"),
           ("Jour fermé", "« Lundi soir » : le restaurant est fermé"),
           ("Question inconnue", "« Vous avez des plats sans gluten ? »"),
           ("SMS", "« Envoyez-moi l'adresse par SMS »")],
    "en": [("Book", "“A table for four tomorrow at 8 pm”"),
           ("Correct yourself", "“Actually 7:30, and we'll be three”"),
           ("Full slot", "“Saturday at 8 pm”: the agent offers another time"),
           ("Closed day", "“Monday evening”: the restaurant is closed"),
           ("Unknown question", "“Do you have gluten-free dishes?”"),
           ("Text", "“Text me the address”")],
}

st.set_page_config(page_title="Décroche AI · Le Petit Bistrot", page_icon="☎", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
:root {
  --ink:#17272b; --ink-2:#394b4f; --muted:#6b7b7f; --faint:#97a3a5; --line:#e4eaeb; --line-2:#edf1f1;
  --bg:#f4f7f8; --card:#ffffff; --teal:#087e78; --teal-2:#05645f; --soft:#eef7f6;
  --caller:#5263a1; --caller-soft:#f3f4fc; --ok:#17a779; --warn:#c2410c; --amber:#e9a23b;
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, system-ui, "Segoe UI", sans-serif;
}
html, body, .stApp, .stApp p, .stApp span, .stApp div, .stApp button, .stApp input, .stApp label { font-family: var(--font); }
.stApp [data-testid="stIconMaterial"], .stApp span[class*="material-symbols"] {
  font-family: "Material Symbols Rounded" !important; }
.stApp { background: var(--bg); color: var(--ink); }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"], footer, #MainMenu { display:none !important; }
.block-container { max-width: 1240px; padding: 0 32px 48px !important; }
[data-testid="stVerticalBlock"] { gap: 14px; }

/* ---- translucent top bar: content scrolls underneath it ---- */
.st-key-topbar { position: sticky; top: 0; z-index: 50; margin: 0 0 4px; padding: 14px 0;
  background: rgba(244,247,248,.72); backdrop-filter: blur(20px) saturate(180%);
  -webkit-backdrop-filter: blur(20px) saturate(180%); border-bottom: 1px solid rgba(228,234,235,.7); }
.brand { display:flex; align-items:center; gap:12px; }
.brand-mark { display:grid; place-items:center; width:40px; height:40px; border-radius:12px; color:#fff;
  font-weight:800; letter-spacing:-.04em; background:linear-gradient(145deg,#13a39b,#087e78);
  box-shadow:0 6px 16px rgba(8,126,120,.22); }
.brand-name { font-size:16px; font-weight:700; letter-spacing:-.02em; color:var(--ink); line-height:1.1; }
.brand-caption { margin-top:3px; font-size:10px; font-weight:700; letter-spacing:.14em; color:var(--muted); }
.pill { display:inline-flex; align-items:center; gap:8px; padding:8px 13px; border:1px solid var(--line);
  border-radius:999px; background:var(--card); color:var(--ink-2); font-size:12px; font-weight:600; white-space:nowrap; }
.dot { width:8px; height:8px; border-radius:50%; background:var(--faint); flex:0 0 8px; }
.dot.live { background:var(--ok); box-shadow:0 0 0 4px rgba(23,167,121,.12); }
.dot.offline { background:var(--amber); box-shadow:0 0 0 4px rgba(233,162,59,.14); }

/* ---- buttons: feedback on press, instantly ---- */
.stButton > button, .stFormSubmitButton > button { border-radius:11px; min-height:40px; font-weight:650;
  transition: transform 100ms ease-out, background-color 150ms ease; }
.stButton > button:active, .stFormSubmitButton > button:active { transform: scale(.97); }
.st-key-new_call button { background:var(--card); color:var(--ink-2); border:1px solid var(--line); }
.st-key-new_call button:hover { border-color:var(--teal); color:var(--teal); }

/* ---- hero ---- */
.hero { position:relative; overflow:hidden; display:flex; justify-content:space-between; align-items:center; gap:28px;
  padding:26px 34px; border-radius:22px; color:#fff;
  background: radial-gradient(120% 140% at 100% 0%, #13a39b 0%, transparent 55%), linear-gradient(135deg,#0d3b3a 0%,#0a2a2c 100%); }
.hero:after { content:""; position:absolute; right:8%; bottom:-140px; width:300px; height:300px; border-radius:50%;
  border:1px solid rgba(255,255,255,.09); }
.eyebrow { font-size:10px; font-weight:800; letter-spacing:.15em; text-transform:uppercase; color:#9de3d5; }
.hero h1 { margin:10px 0 8px; padding:0; font-size:clamp(24px,3vw,34px); line-height:1.06; letter-spacing:-.035em;
  font-weight:750; color:#fff; }
.hero p { max-width:560px; margin:0; font-size:14px; line-height:1.6; color:#c1d9d7; }
.hero-mark { z-index:1; display:grid; place-items:center; flex:0 0 92px; width:92px; height:92px; border-radius:50%;
  border:1px solid rgba(255,255,255,.16); background:rgba(255,255,255,.06); font-size:40px; }

/* ---- stat row ---- */
.stats { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; }
.stat { padding:16px 18px; border:1px solid var(--line); border-radius:16px; background:var(--card); }
.stat-label { font-size:11px; font-weight:650; color:var(--muted); }
.stat-value { display:flex; align-items:center; gap:8px; margin-top:10px; font-size:21px; font-weight:700;
  letter-spacing:-.03em; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.stat-note { margin-top:3px; font-size:11px; color:var(--faint); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }

/* ---- cards (Streamlit containers keyed card_*) ---- */
[class*="st-key-card_"] { padding:0 !important; border:1px solid var(--line); border-radius:18px; background:var(--card);
  box-shadow:0 5px 16px rgba(30,59,61,.03); overflow:hidden; }
[class*="st-key-card_"] > div { gap:0 !important; }
.card-head { display:flex; justify-content:space-between; align-items:center; gap:14px; padding:16px 20px;
  border-bottom:1px solid var(--line-2); }
.card-title { margin:0; font-size:14px; font-weight:700; letter-spacing:-.015em; color:var(--ink); }
.card-sub { margin-top:3px; font-size:11px; color:var(--muted); }
.card-body { padding:16px 20px 22px; }
[data-testid="stMarkdownContainer"] { margin-bottom:0 !important; }
.intro { display:grid; gap:14px; margin:4px 0 2px; }
.live { display:flex; align-items:center; gap:7px; font-size:11px; font-weight:600; color:var(--muted); }

/* ---- conversation ---- */
.transcript { display:flex; flex-direction:column; gap:14px; min-height:220px; max-height:460px; overflow-y:auto;
  padding:20px; scroll-behavior:smooth; }
.msg { display:flex; gap:10px; max-width:88%; align-items:flex-start; }
.msg.agent { align-self:flex-start; }
.msg.caller { align-self:flex-end; flex-direction:row-reverse; }
.avatar { display:grid; place-items:center; flex:0 0 28px; width:28px; height:28px; border-radius:10px; font-size:10px;
  font-weight:800; color:var(--teal); background:#e7f4f2; }
.caller .avatar { color:var(--caller); background:#eceffb; }
.bubble { padding:10px 13px; border:1px solid #e6eded; border-radius:4px 14px 14px 14px; background:#f8fbfb;
  font-size:14px; line-height:1.5; color:var(--ink-2); overflow-wrap:anywhere; }
.caller .bubble { border-color:#e3e7f7; border-radius:14px 4px 14px 14px; background:var(--caller-soft); }
.meta { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:6px 2px 0; font-size:11px; color:var(--faint); }
.caller .meta { justify-content:flex-end; }
.chip { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:999px; font-size:10.5px;
  font-weight:650; color:var(--teal-2); background:var(--soft); }
.chip.ko { color:var(--warn); background:#fff3ed; }
.chip.guard { color:#7a5a00; background:#fff7e0; }
.msg.new { animation: arrive 240ms cubic-bezier(.2,.8,.2,1) both; }
@keyframes arrive { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
.thinking { font-size:12px; color:var(--muted); padding:0 20px 8px; }

/* ---- composer ---- */
.st-key-composer { padding:14px 16px 16px; border-top:1px solid var(--line-2); background:#fcfdfd; }
.st-key-composer [data-testid="stAudioInput"] { border-radius:14px; }
.st-key-composer [data-testid="stTextInput"] input { min-height:42px; border-radius:11px; font-size:14px; }
.st-key-composer [data-testid="stForm"] { border:0; padding:0; }
.st-key-reply audio { width:100%; height:38px; }
.st-key-reply { padding:0 20px 12px; }
.st-key-flag { padding:0 20px 8px; }
.st-key-filler { height:0; overflow:hidden; margin:0 !important; padding:0 !important; }
.st-key-flag [data-testid="stPopover"] button { min-height:32px; font-size:12px; color:var(--muted); background:transparent;
  border:1px solid var(--line); border-radius:999px; }
.hint { font-size:11px; color:var(--faint); margin:2px 2px 8px; }

/* ---- booking ticket ---- */
.ticket { display:grid; gap:12px; }
.ticket-main { display:flex; justify-content:space-between; align-items:flex-end; gap:12px; }
.ticket-time { font-size:34px; font-weight:750; letter-spacing:-.04em; line-height:1; color:var(--ink); }
.ticket-date { margin-top:6px; font-size:13px; font-weight:600; color:var(--ink-2); }
.badge { padding:5px 10px; border-radius:999px; font-size:11px; font-weight:700; color:var(--teal-2); background:var(--soft); }
.badge.none { color:var(--muted); background:#f1f4f4; }
.ticket-row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.field { padding:10px 12px; border:1px solid var(--line-2); border-radius:12px; background:#fbfcfc; }
.field label { display:block; font-size:10.5px; font-weight:650; color:var(--muted); }
.field span { display:block; margin-top:3px; font-size:14px; font-weight:650; color:var(--ink); }
.empty { padding:6px 0 2px; font-size:12.5px; line-height:1.55; color:var(--muted); }
.note { margin-top:2px; font-size:11.5px; color:var(--muted); }

/* ---- latency bars ---- */
.lat { display:grid; gap:11px; }
.lat-row { display:grid; grid-template-columns:86px 1fr 52px; align-items:center; gap:10px; font-size:12px; color:var(--ink-2); }
.bar { height:8px; border-radius:999px; background:#eef2f2; overflow:hidden; }
.bar > i { display:block; height:100%; border-radius:999px; background:var(--teal); }
.bar > i.stt { background:#5b9bd5; } .bar > i.tts { background:#13a39b; }
.lat-row b { text-align:right; font-weight:650; font-variant-numeric: tabular-nums; }
.lat-total { display:flex; justify-content:space-between; padding-top:10px; border-top:1px solid var(--line-2);
  font-size:12px; color:var(--muted); }
.lat-total b { color:var(--ink); font-size:14px; }

/* ---- guide ---- */
.guide { display:grid; gap:11px; }
.guide-item { display:flex; gap:10px; align-items:flex-start; }
.num { display:grid; place-items:center; flex:0 0 22px; width:22px; height:22px; border-radius:8px; font-size:10px;
  font-weight:800; color:var(--teal); background:var(--soft); }
.guide-item strong { display:block; font-size:12px; color:var(--ink); }
.guide-item span { display:block; margin-top:2px; font-size:11.5px; line-height:1.45; color:var(--muted); }

@media (max-width: 900px) { .stats { grid-template-columns:repeat(2,minmax(0,1fr)); } .hero-mark { display:none; } }
@media (prefers-reduced-motion: reduce) {
  .msg.new { animation: fade 200ms ease both; } @keyframes fade { from { opacity:0; } to { opacity:1; } }
  .stButton > button:active, .stFormSubmitButton > button:active { transform:none; }
  .transcript { scroll-behavior:auto; }
}
@media (prefers-reduced-transparency: reduce) { .st-key-topbar { background:var(--bg); backdrop-filter:none; } }
@media (prefers-contrast: more) {
  :root { --line:#9fb0b3; --line-2:#b8c5c7; --muted:#3f5054; --faint:#55666a; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

if "lang" not in st.session_state:
    st.session_state.lang = "fr"
st.session_state.setdefault("voice_name", {"fr": "Denise", "en": "Sonia"})
st.session_state.setdefault("save_audio", False)
st.session_state.setdefault("filler_on", True)
st.session_state.setdefault("filler_index", 0)
lang = st.session_state.lang
FR = lang == "fr"


def t(fr: str, en: str) -> str:
    return fr if FR else en


def secs(ms: float | None) -> str:
    if not ms:
        return "—"
    value = "< 0.01 s" if ms < 10 else f"{ms / 1000:.2f} s"
    return value.replace(".", ",") if FR else value


# ------------------------------------------------------------------------------------ call state
def current_voice() -> str:
    return st.session_state.voice_name.get(st.session_state.lang, "")


def new_call() -> None:
    agent = build_agent(st.session_state.lang)
    logger = CallLogger(st.session_state.lang, agent.label, current_voice(), agent.backend.profile.name)
    st.session_state.update(agent=agent, logger=logger, call_lang=st.session_state.lang, turns=[],
                            last_audio_hash=None, reply_audio=None, reply_format=None, voice_note=None,
                            voice_engine=None, autoplay=False, started_at=time.time())
    say(agent.greeting(), turn=None)
    if st.session_state.filler_on:
        warm_up(FILLERS[st.session_state.lang], st.session_state.lang, voice=current_voice())


def play_filler() -> None:
    """Start a short waiting phrase right away; the real reply replaces it on the next rerun."""
    if not st.session_state.filler_on:
        return
    phrases = FILLERS[st.session_state.lang]
    phrase = phrases[st.session_state.filler_index % len(phrases)]
    st.session_state.filler_index += 1
    try:
        result = speak(phrase, st.session_state.lang, ROOT / "output" / f"filler_{int(time.time() * 1000)}",
                       voice=current_voice())
    except RuntimeError:
        return
    with st.container(key="filler"):
        st.audio(result.path.read_bytes(), format="audio/mpeg" if result.path.suffix == ".mp3" else "audio/wav",
                 autoplay=True)
    result.path.unlink(missing_ok=True)


def say(text: str, turn: dict | None) -> None:
    out = ROOT / "output" / f"reply_{int(time.time() * 1000)}"
    try:
        result = speak(text, st.session_state.lang, out, voice=current_voice())
        st.session_state.reply_audio = result.path.read_bytes()
        st.session_state.reply_format = "mpeg" if result.path.suffix == ".mp3" else "wav"
        st.session_state.voice_engine = f"{result.engine} · {result.voice}"
        st.session_state.voice_note = result.fallback_reason
        st.session_state.autoplay = True
        if turn is not None:
            turn["tts_ms"] = result.ms
            turn["voice_cached"] = result.cached
        result.path.unlink(missing_ok=True)
    except RuntimeError as error:
        st.session_state.reply_audio = None
        st.session_state.voice_engine = None
        st.session_state.voice_note = str(error)


@st.cache_resource(show_spinner=False)
def load_stt():
    from backend.stt import SpeechToText
    return SpeechToText(settings.whisper_model, device=settings.whisper_device,
                        compute_type=settings.whisper_compute_type)


def handle(text: str, stt_ms: float | None = None, wav: bytes | None = None) -> None:
    label_before = st.session_state.agent.label
    result = st.session_state.agent.reply(text)
    switched = st.session_state.agent.label if st.session_state.agent.label != label_before else None
    turn = {"caller": text, "agent": result.text, "tools": result.tool_calls, "stt_ms": stt_ms,
            "llm_ms": result.llm_ms, "tts_ms": None, "tokens": result.tokens_in + result.tokens_out,
            "cost": result.cost_usd, "error": result.error, "unverified": result.unverified_confirmation,
            "repairs": getattr(result, "guard_repairs", 0), "guard_issues": getattr(result, "guard_issues", []),
            "switched_to": switched}
    say(result.text, turn)
    st.session_state.turns.append(turn)
    logger: CallLogger = st.session_state.logger
    index = logger.log_turn(turn, "mic" if wav else "typed")
    if wav and st.session_state.save_audio:
        logger.save_audio(index, wav, text)


if "agent" not in st.session_state or st.session_state.get("call_lang") != lang:
    new_call()

agent = st.session_state.agent
backend = agent.backend
turns: list[dict] = st.session_state.turns
is_llm = isinstance(agent, LLMAgent)
last = turns[-1] if turns else None

# ------------------------------------------------------------------------------------ top bar
with st.container(key="topbar"):
    c_brand, c_status, c_settings, c_lang, c_new = st.columns([3, 2.4, 1.2, 1.5, 1.3], vertical_alignment="center")
    with c_brand:
        st.markdown(
            '<div class="brand"><div class="brand-mark">D.</div><div>'
            '<div class="brand-name">Décroche AI</div>'
            f'<div class="brand-caption">{t("AGENT VOCAL · RESTAURANT", "VOICE AGENT · RESTAURANT")}</div>'
            '</div></div>', unsafe_allow_html=True)
    with c_status:
        label = agent.label.replace("openai/", "") if is_llm else t("Mode hors-ligne", "Offline mode")
        st.markdown(f'<div style="display:flex;justify-content:flex-end"><span class="pill">'
                    f'<span class="dot {"live" if is_llm else "offline"}"></span>{escape(label)}</span></div>',
                    unsafe_allow_html=True)
    with c_settings:
        with st.popover(t("Réglages", "Settings"), use_container_width=True):
            names = list(EDGE_VOICES[lang])
            chosen = st.selectbox(t("Voix de l'agent", "Agent voice"), names,
                                  index=names.index(current_voice()) if current_voice() in names else 0,
                                  help=t("Voix neuronales gratuites de Microsoft. Les voix « multilingues » "
                                         "(Vivienne, Rémy) sont plus expressives.",
                                         "Free Microsoft neural voices. The multilingual ones are more expressive."))
            if chosen != current_voice():
                st.session_state.voice_name[lang] = chosen
                say(st.session_state.agent.greeting(), turn=None)
                st.rerun()
            st.toggle(t("Phrase d'attente pendant que l'agent réfléchit", "Waiting phrase while the agent thinks"),
                      key="filler_on",
                      help=t("Joue « Je regarde ça… » dès que vous avez parlé, pour éviter le silence.",
                             "Plays “Let me check…” as soon as you have spoken, to avoid silence."))
            st.toggle(t("Enregistrer l'audio de l'appelant", "Save the caller's audio"), key="save_audio",
                      help=t("Garde vos enregistrements dans logs/audio pour entraîner la reconnaissance vocale. "
                             "Uniquement avec l'accord de la personne qui parle.",
                             "Keeps recordings in logs/audio to train speech recognition. "
                             "Only with the speaker's consent."))
            st.caption(t("Journal de l'appel : ", "Call log: ") + f"logs/calls/{st.session_state.logger.call_id}.jsonl")
    with c_lang:
        choice = st.segmented_control(t("Langue", "Language"), ["FR", "EN"], default="FR" if FR else "EN",
                                      label_visibility="collapsed", key="lang_choice")
        if choice and choice.lower() != lang:
            st.session_state.lang = choice.lower()
            st.rerun()
    with c_new:
        if st.button(t("Nouvel appel", "New call"), key="new_call", use_container_width=True):
            new_call()
            st.rerun()

# ------------------------------------------------------------------------------------ hero + stats
hero_html = (
    f'<section class="hero"><div style="z-index:1">'
    f'<div class="eyebrow">{t("Démo en direct", "Live demo")} · {escape(backend.profile.name)}</div>'
    f'<h1>{t("Le restaurant répond,<br>même quand personne ne décroche.", "The restaurant answers,<br>even when nobody picks up.")}</h1>'
    f'<p>{t("Parlez comme un client au téléphone : l’agent comprend, vérifie les disponibilités, réserve et ne confirme rien que le système n’a pas validé.", "Speak like a caller: the agent understands, checks availability, books, and never confirms anything the system has not validated.")}</p>'
    '</div><div class="hero-mark">☎</div></section>')

total_last = sum(x for x in (last["stt_ms"], last["llm_ms"], last["tts_ms"]) if x) if last else None
voice_name = (st.session_state.voice_engine or t("Indisponible", "Unavailable")).split("· ")[-1]
stats = [
    (t("Statut", "Status"), f'<span class="dot {"live" if is_llm else "offline"}"></span>'
     + (t("En ligne", "Live") if is_llm else t("Hors-ligne", "Offline")),
     escape(agent.label) if is_llm else t("Règles locales, sans clé", "Local rules, no key")),
    (t("Tours", "Turns"), str(len(turns)), t("Dans cet appel", "In this call")),
    (t("Dernière réponse", "Last reply"), secs(total_last), t("Écoute + réflexion + voix", "Listen + think + speak")),
    (t("Voix", "Voice"), escape(voice_name.replace("Neural", "")), escape(st.session_state.voice_engine or "")),
]
stats_html = '<section class="stats">' + "".join(
    f'<article class="stat"><div class="stat-label">{a}</div><div class="stat-value">{b}</div>'
    f'<div class="stat-note">{c}</div></article>' for a, b, c in stats) + "</section>"
st.markdown(f'<div class="intro">{hero_html}{stats_html}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------------ main grid
left, right = st.columns([1.65, 1], gap="medium")


def message_html(role: str, text: str, meta: str = "", new: bool = False) -> str:
    who = "agent" if role == "agent" else "caller"
    initials = "IA" if role == "agent" else t("VS", "YOU")
    return (f'<div class="msg {who}{" new" if new else ""}"><div class="avatar">{initials}</div><div>'
            f'<div class="bubble">{escape(text)}</div>{f"<div class=meta>{meta}</div>" if meta else ""}</div></div>')


def agent_meta(turn: dict) -> str:
    parts = []
    total = sum(x for x in (turn["stt_ms"], turn["llm_ms"], turn["tts_ms"]) if x)
    if total:
        parts.append(secs(total))
    labels = TOOL_LABELS[lang]
    for c in turn["tools"]:
        ok = c["result"].get("ok")
        reason = REASONS[lang].get(c["result"].get("reason") or "", "")
        text = labels.get(c["name"], c["name"]) + (f" · {reason}" if reason and not ok else "")
        parts.append(f'<span class="chip{"" if ok else " ko"}">{"✓" if ok else "✕"} {escape(text)}</span>')
    if turn.get("switched_to"):
        parts.append(f'<span class="chip guard">{t("Quota épuisé, modèle de secours : ", "Quota used up, backup model: ")}'
                     f'{escape(turn["switched_to"].replace("openai/", ""))}</span>')
    if turn.get("flagged"):
        parts.append(f'<span class="chip ko">{t("Signalée", "Flagged")}</span>')
    if turn.get("repairs"):
        parts.append(f'<span class="chip guard">{t("Réponse vérifiée et corrigée", "Reply checked and corrected")}</span>')
    if turn.get("unverified"):
        parts.append(f'<span class="chip ko">{t("Confirmation non vérifiée", "Unverified confirmation")}</span>')
    return " ".join(parts)


with left:
    with st.container(key="card_conversation"):
        elapsed = int(time.time() - st.session_state.started_at)
        st.markdown(
            f'<div class="card-head"><div><div class="card-title">Conversation</div>'
            f'<div class="card-sub">{t("Ce que dit l’appelant et ce que répond l’agent", "What the caller says and what the agent answers")}</div></div>'
            f'<div class="live"><span class="dot {"live" if is_llm else "offline"}"></span>'
            f'{t("EN APPEL", "ON CALL")} · {elapsed // 60:02d}:{elapsed % 60:02d}</div></div>', unsafe_allow_html=True)
        bubbles = [message_html("agent", agent.greeting(), new=not turns)]
        for i, turn in enumerate(turns):
            newest = i == len(turns) - 1
            caller_meta = f'🎙 {secs(turn["stt_ms"])}' if turn["stt_ms"] else t("tapé", "typed")
            bubbles.append(message_html("caller", turn["caller"], caller_meta, new=newest))
            bubbles.append(message_html("agent", turn["agent"], agent_meta(turn), new=newest))
            if turn["error"]:
                bubbles.append(f'<div class="meta"><span class="chip ko">{escape(turn["error"][:140])}</span></div>')
        st.markdown('<div class="transcript">' + "".join(bubbles) + "</div>", unsafe_allow_html=True)

        if turns:
            with st.container(key="flag"):
                last_turn = turns[-1]
                if last_turn.get("flagged"):
                    st.caption(t("Dernière réponse signalée : brouillon de scénario dans ", "Last reply flagged: draft scenario in ")
                               + last_turn["flagged"])
                else:
                    with st.popover(t("👎 Mauvaise réponse ?", "👎 Wrong answer?")):
                        comment = st.text_input(t("Qu'est-ce qui n'allait pas ?", "What was wrong?"),
                                                placeholder=t("Ex. : a réservé le mauvais jour", "e.g. booked the wrong day"))
                        if st.button(t("Signaler", "Flag it"), type="primary"):
                            path = st.session_state.logger.flag(len(turns), comment)
                            last_turn["flagged"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                            st.rerun()
        if st.session_state.reply_audio:
            with st.container(key="reply"):
                st.audio(st.session_state.reply_audio, format=f"audio/{st.session_state.reply_format}",
                         autoplay=st.session_state.autoplay)
                st.session_state.autoplay = False  # play once, not on every rerun

        with st.container(key="composer"):
            audio = st.audio_input(t("Parler à l'agent", "Talk to the agent"), key=f"mic_{len(turns)}",
                                   label_visibility="collapsed")
            st.markdown(f'<div class="hint">{t("Appuyez sur le micro, parlez, puis arrêtez : l’agent répond à voix haute.", "Press the mic, speak, then stop: the agent answers out loud.")}</div>',
                        unsafe_allow_html=True)
            with st.form("typed", clear_on_submit=True, border=False):
                c_in, c_send = st.columns([5, 1], vertical_alignment="bottom")
                typed = c_in.text_input(t("Message", "Message"), label_visibility="collapsed",
                                        placeholder=t("Ou écrivez ce que dit l’appelant…", "Or type what the caller says…"))
                sent = c_send.form_submit_button(t("Envoyer", "Send"), type="primary", use_container_width=True)

        if audio is not None:
            data = audio.getvalue()
            digest = hashlib.sha1(data).hexdigest()
            if digest != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = digest
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                    fh.write(data)
                    path = Path(fh.name)
                try:
                    play_filler()
                    with st.spinner(t("Je vous écoute…", "Listening…")):
                        started = time.perf_counter()
                        transcription = load_stt().transcribe(
                            path, language=lang, initial_prompt=STT_PROMPT[lang],
                            vad_threshold=settings.whisper_vad_threshold)
                        stt_ms = (time.perf_counter() - started) * 1000
                    with st.spinner(t("L’agent réfléchit…", "The agent is thinking…")):
                        handle(transcription.text, stt_ms, wav=data)
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))
                finally:
                    path.unlink(missing_ok=True)
        if sent and typed.strip():
            play_filler()
            with st.spinner(t("L’agent réfléchit…", "The agent is thinking…")):
                handle(typed.strip())
            st.rerun()

with right:
    active = backend.active_bookings()
    b = active[-1] if active else None
    with st.container(key="card_booking"):
        badge = (f'<span class="badge">{escape(b["booking_id"])}</span>' if b
                 else f'<span class="badge none">{t("Aucune", "None")}</span>')
        st.markdown(f'<div class="card-head"><div><div class="card-title">{t("Réservation", "Booking")}</div>'
                    f'<div class="card-sub">{t("Ce que le système a vraiment enregistré", "What the system actually recorded")}</div></div>{badge}</div>',
                    unsafe_allow_html=True)
        if b:
            extra = ""
            cancelled = [x["booking_id"] for x in backend.bookings if x["status"] == "cancelled"]
            if cancelled:
                extra += f'<div class="note">{t("Annulée(s) : ", "Cancelled: ")}{escape(", ".join(cancelled))}</div>'
            body = (f'<div class="ticket"><div class="ticket-main"><div><div class="ticket-time">{say_time(b["time"])}</div>'
                    f'<div class="ticket-date">{escape(b["date_label"].capitalize())}</div></div>'
                    f'<span class="badge">✓ {t("Confirmée", "Confirmed")}</span></div>'
                    f'<div class="ticket-row"><div class="field"><label>{t("Couverts", "Party")}</label><span>{b["party_size"]}</span></div>'
                    f'<div class="field"><label>{t("Nom", "Name")}</label><span>{escape(b["name"])}</span></div></div>{extra}</div>')
        else:
            body = (f'<div class="empty">{t("Rien n’est réservé pour l’instant. Une réservation n’apparaît ici que si l’outil de réservation l’a acceptée.", "Nothing booked yet. A booking only appears here once the booking tool has accepted it.")}</div>')
        if backend.sms_outbox:
            sms = backend.sms_outbox[-1]
            body += f'<div class="note">SMS → {escape(sms["to"])} : {escape(sms["message"])}</div>'
        if backend.messages:
            body += f'<div class="note">{t("Question transmise : ", "Question passed on: ")}{escape(backend.messages[-1]["question"])}</div>'
        st.markdown(f'<div class="card-body">{body}</div>', unsafe_allow_html=True)

    with st.container(key="card_latency"):
        st.markdown(f'<div class="card-head"><div><div class="card-title">{t("Temps de réponse", "Response time")}</div>'
                    f'<div class="card-sub">{t("Dernier tour, étape par étape", "Last turn, step by step")}</div></div></div>',
                    unsafe_allow_html=True)
        if last and total_last:
            rows = [(t("Écoute", "Listen"), last["stt_ms"], "stt"), (t("Réflexion", "Think"), last["llm_ms"], "llm"),
                    (t("Voix", "Voice"), last["tts_ms"], "tts")]
            bars = "".join(
                f'<div class="lat-row"><span>{name}</span><div class="bar"><i class="{cls}" '
                f'style="width:{max(2, (v or 0) / total_last * 100):.0f}%"></i></div><b>{secs(v)}</b></div>'
                for name, v, cls in rows)
            extra = f' · {last["tokens"]} tokens' if last["tokens"] else ""
            lat = (f'<div class="lat">{bars}<div class="lat-total"><span>Total{extra}</span>'
                   f'<b>{secs(total_last)}</b></div></div>')
        else:
            lat = f'<div class="empty">{t("Les temps apparaîtront après le premier échange.", "Timings appear after the first exchange.")}</div>'
        st.markdown(f'<div class="card-body">{lat}</div>', unsafe_allow_html=True)

    with st.container(key="card_guide"):
        st.markdown(f'<div class="card-head"><div><div class="card-title">{t("À essayer", "Try this")}</div>'
                    f'<div class="card-sub">{t("Le scénario de démo", "The demo script")}</div></div></div>',
                    unsafe_allow_html=True)
        items = "".join(f'<div class="guide-item"><div class="num">{i}</div><div><strong>{escape(a)}</strong>'
                        f'<span>{escape(b_)}</span></div></div>' for i, (a, b_) in enumerate(TRY_IT[lang], 1))
        st.markdown(f'<div class="card-body"><div class="guide">{items}</div></div>', unsafe_allow_html=True)

if st.session_state.voice_note:
    st.caption(t("Voix : ", "Voice: ") + st.session_state.voice_note)
