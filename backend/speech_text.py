"""Turn the agent's written reply into text that sounds natural when spoken.

The screen keeps the written form ("R-0001", "06 12 34 56 78"); only the voice gets
this version. Without it, a neural voice reads "R-0001" as "R tiret zéro zéro zéro un"
and a phone number digit by digit, which immediately sounds machine-made.
"""

from __future__ import annotations

import re

DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": " ", "−": "-",
                        " ": " ", " ": " "})
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")


def _reference(m: re.Match) -> str:
    return f"{m.group(1)} {int(m.group(2))}"  # R-0007 -> "R 7"


def _phone(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    if digits.startswith("33"):
        digits = "0" + digits[2:]
    pairs = [digits[i:i + 2] for i in range(0, len(digits), 2)]
    return ", ".join(pairs)  # short pauses between pairs, the way people dictate numbers


def to_speech(text: str, language: str = "fr") -> str:
    s = text.translate(DASHES)
    s = EMOJI.sub("", s)
    s = re.sub(r"[*_`#>]+", "", s)  # stray markdown
    s = re.sub(r"\s*\([^)]*\)", "", s)  # parentheses read badly aloud
    s = re.sub(r"\b([RAM])-0*(\d+)\b", _reference, s)
    s = re.sub(r"(?:\+33\s?|\b0)[1-9](?:[\s.]?\d{2}){4}\b", _phone, s)
    if language == "fr":
        s = re.sub(r"\b(\d{1,2})h(\d{2})\b", r"\1 heures \2", s)
        s = re.sub(r"\b(\d{1,2})h\b", lambda m: f"{m.group(1)} heure" + ("s" if int(m.group(1)) > 1 else ""), s)
        s = re.sub(r"\b1 heure", "une heure", s)
        s = s.replace(" € ", " euros ").replace("€", " euros")
    s = re.sub(r"\s{2,}", " ", s).strip()
    s = re.sub(r"\s+([,.!?;:])", r"\1", s) if language == "en" else s
    return s
