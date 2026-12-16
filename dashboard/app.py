"""Décroche AI — restaurant phone agent dashboard (Streamlit).

streamlit run dashboard/app.py
"""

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
from backend.voice import speak  # noqa: E402

STT_PROMPT = {
    "fr": ("Appel au restaurant Le Petit Bistrot. Je voudrais réserver une table pour deux personnes "
           "demain à 20h, au nom de Dupont. Mon numéro est le 06 12 34 56 78."),
    "en": "Call to Le Petit Bistrot restaurant. I'd like a table for two tomorrow at 8 pm, under the name Smith.",
}

st.set_page_config(page_title="Décroche AI | Le Petit Bistrot", page_icon="☎", layout="wide")

st.markdown(
    """
    <style>
    :root { --navy:#08172b; --blue:#1677ff; --cyan:#37b7c3; --ink:#15233c;
            --muted:#667085; --line:#e7edf5; --ok:#0f9d58; --warn:#b54708; }
    .stApp { background:
        radial-gradient(circle at 92% 8%, rgba(55,183,195,.11), transparent 20rem),
        linear-gradient(135deg, #f7f9fc 0%, #eef3f9 100%); }
    section[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid var(--line); }
    .block-container { max-width:1180px; padding-top:1rem; padding-bottom:2rem; }
    header[data-testid="stHeader"] { background:transparent; }
    .topbar { display:flex; align-items:center; justify-content:space-between; background:var(--navy);
              color:white; border-radius:16px; padding:18px 22px; margin-bottom:18px;
              box-shadow:0 14px 35px rgba(8,23,43,.14); }
    .brand { display:flex; align-items:center; gap:12px; }
    .brandmark { width:44px; height:44px; border-radius:12px; display:grid; place-items:center;
                 background:linear-gradient(135deg,#1677ff,#37b7c3); font-size:22px; }
    .brand h1 { font-size:21px; margin:0; line-height:1.1; color:white; }
    .brand p { margin:4px 0 0; color:#bac8db; font-size:12px; }
    .live-pill { background:#11335c; color:#b9e9ff; border:1px solid #28527b; border-radius:999px;
                 padding:8px 12px; font-size:12px; }
    .section-title { color:var(--ink); font-size:16px; font-weight:700; margin-bottom:10px; }
    .metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    .metric { background:#f8fafc; border:1px solid var(--line); border-radius:11px; padding:10px 12px; }
    .metric label { display:block; color:var(--muted); font-size:11px; margin-bottom:3px; }
    .metric span { color:var(--ink); font-size:14px; font-weight:700; }
    .message { border-radius:12px; padding:11px 13px; margin:7px 0; font-size:14px; }
    .customer-msg { background:#eef5ff; border-left:3px solid #1677ff; }
    .agent-msg { background:#effaf8; border-left:3px solid #37b7c3; }
    .tool { font-family:ui-monospace,Menlo,monospace; font-size:12px; background:#f8fafc;
            border:1px solid var(--line); border-radius:9px; padding:7px 9px; margin:5px 0; }
    .tool.ok { border-left:3px solid var(--ok); } .tool.ko { border-left:3px solid var(--warn); }
    div[data-testid="stAudioInput"] { border:1px dashed #b9c7dc; border-radius:14px; background:#fbfdff; padding:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

language = st.sidebar.radio("Langue de l'appel / Call language", ["Français", "English"], index=0)
lang = "fr" if language == "Français" else "en"
FR = lang == "fr"


def t(fr: str, en: str) -> str:
    return fr if FR else en


def new_call() -> None:
    agent = build_agent(lang)
    st.session_state.update(agent=agent, lang=lang, turns=[], last_audio_hash=None,
                            reply_audio=None, reply_format=None, voice_note=None)
    say(agent.greeting(), turn=None)


def say(text: str, turn: dict | None) -> None:
    """Speak `text` and keep the audio for autoplay; records TTS time in `turn`."""
    out = ROOT / "output" / f"reply_{int(time.time() * 1000)}"
    try:
        result = speak(text, lang, out)
        st.session_state.reply_audio = result.path.read_bytes()
        st.session_state.reply_format = "mpeg" if result.path.suffix == ".mp3" else "wav"
        st.session_state.voice_note = f"{result.engine} · {result.voice}"
        if result.fallback_reason:
            st.session_state.voice_note += f" (fallback: {result.fallback_reason})"
        if turn is not None:
            turn["tts_ms"] = result.ms
        result.path.unlink(missing_ok=True)
    except RuntimeError as error:
        st.session_state.reply_audio = None
        st.session_state.voice_note = str(error)


@st.cache_resource(show_spinner=False)
def load_stt():
    from backend.stt import SpeechToText
    return SpeechToText(settings.whisper_model, device=settings.whisper_device,
                        compute_type=settings.whisper_compute_type)


def handle(text: str, stt_ms: float | None = None) -> None:
    agent = st.session_state.agent
    result = agent.reply(text)
    turn = {"caller": text, "agent": result.text, "tools": result.tool_calls, "stt_ms": stt_ms,
            "llm_ms": result.llm_ms, "tts_ms": None, "tokens": result.tokens_in + result.tokens_out,
            "cost": result.cost_usd, "error": result.error, "unverified": result.unverified_confirmation,
            "repairs": getattr(result, "guard_repairs", 0)}
    say(result.text, turn)
    st.session_state.turns.append(turn)


if st.session_state.get("lang") != lang or "agent" not in st.session_state:
    new_call()

agent = st.session_state.agent
backend = agent.backend
engine_label = (f"LLM · {agent.label}" if isinstance(agent, LLMAgent)
                else t("Mode hors-ligne (règles)", "Offline mode (rules)"))

st.sidebar.markdown(f"**{t('Agent', 'Agent')}** : {engine_label}")
st.sidebar.markdown(f"**STT** : faster-whisper {settings.whisper_model} ({settings.whisper_compute_type})")
if st.session_state.voice_note:
    st.sidebar.markdown(f"**{t('Voix', 'Voice')}** : {st.session_state.voice_note}")
if not isinstance(agent, LLMAgent):
    st.sidebar.info(t("Ajoutez GROQ_API_KEY dans .env pour utiliser le vrai LLM.",
                      "Add GROQ_API_KEY to .env to use the real LLM."))
if st.sidebar.button(t("Nouvel appel", "New call"), type="primary"):
    new_call()
    st.rerun()

st.markdown(
    f"""
    <div class="topbar">
      <div class="brand"><div class="brandmark">☎</div>
        <div><h1>Décroche AI · {backend.profile.name}</h1>
        <p>{t('Agent vocal qui répond au téléphone du restaurant', 'Voice agent answering the restaurant phone')}</p></div>
      </div>
      <div class="live-pill">● {engine_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.5, 1], gap="medium")

with left:
    with st.container(border=True):
        st.markdown(f'<div class="section-title">{t("Parler à l’agent", "Talk to the agent")}</div>',
                    unsafe_allow_html=True)
        audio = st.audio_input(t("Appuyez, parlez, puis arrêtez l'enregistrement",
                                 "Press, speak, then stop the recording"), key=f"mic_{len(st.session_state.turns)}")
        if audio is not None:
            data = audio.getvalue()
            digest = hashlib.sha1(data).hexdigest()
            if digest != st.session_state.last_audio_hash:
                st.session_state.last_audio_hash = digest
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                    fh.write(data)
                    path = Path(fh.name)
                try:
                    with st.spinner(t("Transcription…", "Transcribing…")):
                        started = time.perf_counter()
                        transcription = load_stt().transcribe(
                            path, language=lang, initial_prompt=STT_PROMPT[lang],
                            vad_threshold=settings.whisper_vad_threshold)
                        stt_ms = (time.perf_counter() - started) * 1000
                    with st.spinner(t("L'agent réfléchit…", "The agent is thinking…")):
                        handle(transcription.text, stt_ms)
                    st.rerun()
                except RuntimeError as error:
                    st.error(str(error))
                finally:
                    path.unlink(missing_ok=True)

        with st.form("typed", clear_on_submit=True, border=False):
            typed = st.text_input(t("Ou tapez la phrase de l'appelant", "Or type what the caller says"),
                                  placeholder=t("Je voudrais une table pour deux demain à 20h",
                                                "I'd like a table for two tomorrow at 8 pm"))
            if st.form_submit_button(t("Envoyer", "Send")) and typed.strip():
                with st.spinner(t("L'agent réfléchit…", "The agent is thinking…")):
                    handle(typed.strip())
                st.rerun()

        if st.session_state.reply_audio:
            st.caption(t("Réponse de l'agent", "Agent reply"))
            st.audio(st.session_state.reply_audio, format=f"audio/{st.session_state.reply_format}", autoplay=True)

    with st.container(border=True):
        st.markdown('<div class="section-title">Conversation</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="message agent-msg"><b>Agent</b><br>{agent.greeting()}</div>', unsafe_allow_html=True)
        for turn in st.session_state.turns:
            st.markdown(f'<div class="message customer-msg"><b>{t("Client", "Caller")}</b><br>{turn["caller"]}</div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="message agent-msg"><b>Agent</b><br>{turn["agent"]}</div>', unsafe_allow_html=True)
            if turn["error"]:
                st.warning(turn["error"])
            if turn.get("repairs"):
                st.caption(t(f"Contrôle : réponse corrigée {turn['repairs']} fois avant d'être prononcée.",
                             f"Check: reply corrected {turn['repairs']} time(s) before being spoken."))
            if turn["unverified"]:
                st.warning(t("Attention : l'agent a annoncé une confirmation sans action réussie.",
                             "Warning: the agent announced a confirmation without a successful action."))

with right:
    with st.container(border=True):
        st.markdown(f'<div class="section-title">{t("Réservation", "Booking")}</div>', unsafe_allow_html=True)
        active = backend.active_bookings()
        b = active[-1] if active else None
        fields = (
            (t("Statut", "Status"), t("Confirmée", "Confirmed") if b else t("Aucune", "None yet")),
            (t("Référence", "Reference"), b["booking_id"] if b else None),
            (t("Date", "Date"), b["date_label"] if b else None),
            (t("Heure", "Time"), say_time(b["time"]) if b else None),
            (t("Couverts", "Party"), b["party_size"] if b else None),
            (t("Nom", "Name"), b["name"] if b else None),
        )
        st.markdown('<div class="metric-grid">' + "".join(
            f'<div class="metric"><label>{k}</label><span>{v if v is not None else "—"}</span></div>' for k, v in fields)
            + "</div>", unsafe_allow_html=True)
        cancelled = [x for x in backend.bookings if x["status"] == "cancelled"]
        if cancelled:
            st.caption(t("Annulées : ", "Cancelled: ") + ", ".join(x["booking_id"] for x in cancelled))
        if backend.sms_outbox:
            st.caption(f"SMS → {backend.sms_outbox[-1]['to']} : {backend.sms_outbox[-1]['message']}")
        if backend.messages:
            st.caption(t("Message transmis : ", "Message passed on: ") + backend.messages[-1]["question"])

    last = st.session_state.turns[-1] if st.session_state.turns else None
    with st.container(border=True):
        st.markdown(f'<div class="section-title">{t("Latence du dernier tour", "Last turn latency")}</div>',
                    unsafe_allow_html=True)

        def ms(v):
            return f"{v / 1000:.2f} s" if v else "—"
        total = None
        if last:
            total = sum(x for x in (last["stt_ms"], last["llm_ms"], last["tts_ms"]) if x)
        cells = (("STT", ms(last and last["stt_ms"])), ("LLM + " + t("outils", "tools"), ms(last and last["llm_ms"])),
                 (t("Voix", "Voice"), ms(last and last["tts_ms"])), ("Total", ms(total)),
                 ("Tokens", last["tokens"] if last and last["tokens"] else "—"),
                 (t("Coût", "Cost"), f"${last['cost']:.5f}" if last and last["cost"] else "—"))
        st.markdown('<div class="metric-grid">' + "".join(
            f'<div class="metric"><label>{k}</label><span>{v}</span></div>' for k, v in cells) + "</div>",
            unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(f'<div class="section-title">{t("Outils appelés", "Tools called")}</div>', unsafe_allow_html=True)
        if last and last["tools"]:
            for c in last["tools"]:
                ok = c["result"].get("ok")
                args = ", ".join(f"{k}={v}" for k, v in c["args"].items())
                st.markdown(f'<div class="tool {"ok" if ok else "ko"}">{c["name"]}({args}) → '
                            f'{"ok" if ok else c["result"].get("reason") or c["result"].get("error")}</div>',
                            unsafe_allow_html=True)
        else:
            st.caption(t("Aucun outil au dernier tour.", "No tool on the last turn."))
