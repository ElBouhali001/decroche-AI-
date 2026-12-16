# Décroche AI

Voice agent that answers the phone for a small business. The prototype is a restaurant,
Le Petit Bistrot: the caller speaks French (or English), the agent understands, checks
availability, books or cancels a table, gives hours, address and menu, texts the address,
and passes unknown questions to the restaurant instead of inventing an answer.

Pipeline: microphone → faster-whisper (speech-to-text) → LLM with tool calling →
booking tools → French neural voice.

- **Ears**: faster-whisper `small` int8, with the evaluation work in `evaluation/` and `training/`.
- **Brain**: any OpenAI-compatible LLM (Groq by default, free tier). Without a key, an
  offline rule-based agent drives the same tools so the demo never breaks.
- **Hands**: `backend/tools.py` + `backend/business.py`. The agent can only confirm what a
  tool returned with `ok=true`.
- **Mouth**: ElevenLabs if configured, otherwise Microsoft's free neural voice through
  `edge-tts` (`fr-FR-DeniseNeural`), otherwise macOS `say`.

The tool registry, the restaurant backend, the prompt rules and the call scenarios are
adapted from Kishan Manthri's engine in the team repository.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env        # then add GROQ_API_KEY (free at console.groq.com)
```

## Run the demo

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501`. The agent greets you; press the microphone, speak, stop.
The agent's spoken reply plays automatically. The right panel shows the booking, the
tools called and the latency of each stage (STT, LLM + tools, voice).

Things to try: « Une table pour quatre demain à 20h », then « non plutôt 19h30 »;
« samedi à 20h » (full, alternatives offered); « lundi » (closed); « vous avez des plats
sans gluten ? » (unknown, offers to pass the question on); « envoyez-moi l'adresse par SMS ».

## Test the agent with the real LLM

```bash
python -m evaluation.run_scenarios              # LLM from .env
python -m evaluation.run_scenarios --repeats 3  # more runs for stable numbers
python -m evaluation.run_scenarios --offline    # rule-based agent
```

Nine call scenarios in `scenarios/*.yaml` (booking, corrections, change after
confirmation, full slot, closed day, hours, SMS, unknown information, interruption).
Each run reports success rate, unverified confirmations (the agent said "confirmed"
without a successful tool call), latency per turn, tokens and cost per call, written
to `experiments/results/`.

## Use it for another business

Copy `businesses/le_petit_bistrot.json`, change the name, address, opening slots,
closed days and information, and point `BUSINESS_PROFILE` in `.env` to the new file.

## Run tests

```bash
python -m pytest -q
```

## Speech recognition evaluation and fine-tuning

```bash
# WER per language + phone/name/city accuracy, on clean audio and on a simulated phone line
python -m evaluation.run_wer --metadata dataset/test.csv --models base small large-v3-turbo
python -m evaluation.run_wer --metadata dataset/test.csv --models small --telephone
```

Results go to `experiments/results/` (`summary.csv` keeps every run). The
fine-tuning workflow, data rules and the decision gate are in
`training/README.md`. `notebooks/finetune_check.ipynb` runs quick checks on
the same code.

## Legacy

`backend/support.py`, `backend/reservation.py`, `backend/llm.py` and `backend/main.py`
are the earlier telecom-support prototype. The dashboard no longer uses them; they are
kept with their tests for reference.

## Before a demo

See `DEMO.md`: rehearse on the backup model, run `python -m evaluation.preflight --ping`, and keep a
recorded call as a backup. The agent remembers which models are out of quota in `logs/quota.json`,
switches to the next free model automatically, and plays a short waiting phrase while it thinks
(Réglages in the top bar).
