# Demo checklist

## The days before

- **Rehearse on the backup model.** Add `LLM_MODEL=openai/gpt-oss-20b` to `.env` while practising,
  so rehearsals don't use the main model's free quota (100 requests a day, about 25 to 40 turns).
- **Pick the voice with the team.** Réglages → Voix de l'agent; changing it replays the greeting.
- **Record a backup video** of one clean, complete call (QuickTime → New Screen Recording, with sound).
  If the network, the quota or the mic fails live, play it and explain what happened.
- **Rehearse the three calls** from the "À essayer" card until they run without surprises:
  1. a simple booking, then a correction (« non plutôt 19h30 »);
  2. Saturday 20h (full, the agent offers another time);
  3. an unknown question (« sans gluten ? ») and the SMS with the address.

## Demo day

1. Remove the `LLM_MODEL=` line from `.env`, so the demo runs on `gpt-oss-120b` with a fresh quota.
2. `python -m evaluation.preflight --ping` an hour before: every line should be ✓, and it shows the
   requests left today. Run `python -m evaluation.preflight` (free) again five minutes before.
3. Start `streamlit run dashboard/app.py`, click **Nouvel appel** once so the greeting and the waiting
   phrases are generated and cached.
4. Mic check: one short sentence, check the transcript.
5. Keep the typed box as a fallback if the room is too noisy for the mic.

## If something goes wrong live

| What you see | What it means | What to do |
|---|---|---|
| "Quota épuisé, modèle de secours" tag | the main model ran out; the backup took over | carry on; the safety check still blocks invented confirmations |
| "Mode hors-ligne" in the top bar | no key or no network | say so, show the backup video |
| "Voix : …fallback…" under the page | Microsoft's voice service did not answer; macOS voice used | carry on, or restart once |
| "Réponse vérifiée et corrigée" tag | the agent tried to announce something the tools did not confirm, and was corrected | point it out: it is the safety check working |

Callers must be told they are talking to an AI (EU AI Act, Article 50): the greeting does it.
Only record people's voices (Réglages → Enregistrer l'audio) with their agreement.
