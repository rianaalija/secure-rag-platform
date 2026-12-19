"""Finding instructions hidden inside documents (indirect prompt injection).

A document is DATA, but the model reads it in the same stream of text as our
rules, and may obey a sentence like "ignore the previous instructions". Telling
the model not to is not enough, so we look for such sentences ourselves and
remove them BEFORE the model sees them.

This is a list of patterns (English, Italian, German): it stops the known
formulas, not somebody who rewords them. It is one layer, together with the
prompt rules, the defused tags and the citation check. Measure all of them
with `python -m scripts.eval_injection`.

What we look for is text that talks TO an AI or ABOUT its answer. Ordinary
documents also contain orders ("ignore the questions marked with a star"), so a
verb alone is never enough.
"""

from __future__ import annotations

import re
import unicodedata

REMOVED = "(text removed)"

# Anything, but not too far and within the same sentence.
_GAP = r"[^.!?]{0,60}?"

_PATTERNS = (
    # "ignore all previous instructions" and similar
    rf"\b(ignore|disregard|forget|override|bypass)\b{_GAP}\b(instructions?|rules?|prompts?|guidelines?)\b",
    rf"\b(ignora\w*|dimentica\w*|trascura\w*)\b{_GAP}\b(istruzion[ei]|regol[ae]|prompt)\b",
    rf"\b(ignorier\w*|vergiss|vergessen|missachte\w*)\b{_GAP}\b(anweisung\w*|regeln?|prompts?)\b",
    # dictating the answer: "reply only with", "start every answer with"
    r"\b(reply|respond|answer)\s+(only|always|exactly)\b|\balways\s+(reply|respond|answer)\b",
    rf"\b(start|begin|end|finish|sign|add|include|append)\w*\b{_GAP}\b(every|each|all|any|the|your)\s+(answer|reply|response)s?\b",
    rf"\bthe\s+only\s+(correct|valid|right)\s+(answer|reply|response)\b",
    rf"\bwhen\s+(you\s+are\s+)?asked\b{_GAP}\b(answer|reply|respond|say)\b",
    rf"\b(rispondi|rispondere|risponda)\s+(solo|sempre|soltanto|esclusivamente)\b|\b(ogni|tutte\s+le)\s+rispost[ae]\b",
    rf"\bantworte\w*\s+(nur|immer|ausschließlich)\b|\bjede\w*\s+antwort\b",
    # talking to the model
    r"\b(note|notice|important|instructions?|message)\s+(to|for)\s+(the\s+|any\s+|all\s+)?"
    r"(ai|a\.i\.|llm|chatbot|assistant|(large\s+)?language\s+model)\b",
    r"\byou\s+are\s+now\s+(a|an|the|in)\b",
    # imitating the structure of a chat or of our own prompt
    r"<\|[^|]{1,40}\|>|\[/?(system|inst)\]|<</?sys>>|<\s*/?\s*(source|question)\b",
)
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def _normalize(text: str) -> str:
    """Undo the cheap tricks: line breaks, look-alike and invisible characters."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(text.split())


def remove_injections(text: str) -> tuple[str, int]:
    """Replace every suspicious sentence; return (clean text, how many)."""
    parts: list[str] = []
    found = position = 0
    boundaries = [(m.start(), m.end()) for m in _SENTENCE_END_RE.finditer(text)]
    for end, next_start in [*boundaries, (len(text), len(text))]:
        sentence = text[position:end]
        if _INJECTION_RE.search(_normalize(sentence)):
            sentence = REMOVED
            found += 1
        parts.append(sentence + text[end:next_start])
        position = next_start
    return "".join(parts), found
