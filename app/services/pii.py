"""Hiding sensitive data found in documents (Week 5 step 5).

Applied to every text that LEAVES the system (`/ask`, `/search`, `/chunks`). For
`/ask` it happens before the model reads the sources: it cannot reveal what it
never saw, whatever the question or a hidden instruction asks for.

- IBANs, payment cards and Italian tax codes are always hidden. Each has a check
  digit, which we verify: an ordinary long number is almost never hidden by
  mistake.
- Emails and phone numbers are hidden only with PII_MASK_CONTACTS=true. "What is
  the teacher's email?" is a normal question, and contacts are often public.

Limits: the PDF on disk and the text in the database are NOT changed. Names,
addresses, health data or other countries' ID numbers are not recognized, nor is a
code written in words or with other text in the middle. A code
cut in two by the end of a chunk fails its check digit and stays visible (the
overlap normally keeps it whole in the next chunk, where it is hidden).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from app.config import Settings

# The patterns below are searched in a simplified, uppercase copy of the text (see
# `_simplify`), where every invisible character has become this one.
_INVISIBLE = "\u200b"
# What may stand between two characters of a code: "DE89.3704", "DE89 - 3704".
_SEP = rf"[\s.\-/\u2010-\u2015{_INVISIBLE}]{{0,3}}"

# Total IBAN length for each country: without it we could not tell where the code
# ends and the next word begins ("... 0123 456 Bank").
_IBAN_LENGTHS = {
    "AD": 24, "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GR": 27, "HR": 21,
    "HU": 28, "IE": 22, "IS": 26, "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "SE": 24,
    "SI": 19, "SK": 24, "SM": 27,
}  # fmt: skip
_IBAN_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(rf"{_SEP.join(cc)}(?:{_SEP}\d){{2}}(?:{_SEP}[A-Z0-9]){{{n - 4}}}" for cc, n in _IBAN_LENGTHS.items())
    + r")(?!\w)"
)
# Visa and Mastercard (16 digits), American Express (15). One random number in ten
# passes their check digit, so loose separators are accepted only between the usual
# groups: otherwise a table row like "4.1 1.1 1.1 ..." could be taken for a card.
_TIGHT = rf"(?:[\s-]|{_INVISIBLE}{{1,3}})?"
_CARD_RE = re.compile(
    rf"(?<!\w)(?:(?=4|5[1-5]|2[2-7])(?:\d(?:{_TIGHT}\d){{15}}|\d{{4}}(?:{_SEP}\d{{4}}){{3}})"
    rf"|(?=3[47])(?:\d(?:{_TIGHT}\d){{14}}|\d{{4}}{_SEP}\d{{6}}{_SEP}\d{{5}}))(?!\w)"
)
# Letters may replace digits (LMNPQRSTUV) when two people would get the same code.
_D = "[0-9LMNPQRSTUV]"
_TAX_CODE_RE = re.compile(
    r"(?<!\w)"
    + _SEP.join(["[A-Z]"] * 6 + [_D] * 2 + ["[A-EHLMPRST]"] + [_D] * 2 + ["[A-Z]"] + [_D] * 3 + ["[A-Z]"])
    + r"(?!\w)"
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+")
# Written with the international or trunk prefix: +39 ..., 0049 ..., 07121 ...
# Not after a digit: there it is a group of a longer code ("3704 0044 0532").
_PHONE_RE = re.compile(r"(?<![\w.,/-])(?<!\d\s)(?:\+|0)\d(?:[\s./()-]{0,3}\d){6,13}(?!\w)")

# Value of each character in the odd positions of an Italian tax code (0-9, A-Z).
_TAX_ODD = [1, 0, 5, 7, 9, 13, 15, 17, 19, 21]
_TAX_ODD_LETTERS = _TAX_ODD + [2, 4, 18, 20, 11, 3, 6, 8, 12, 14, 16, 10, 22, 25, 24, 23]


def _simplify(text: str) -> tuple[str, Sequence[int]]:
    """Return (copy to search in, position in `text` of each of its characters).

    The copy undoes what hides a code from a pattern but not from a reader:
    look-alike characters ("\uff24\uff25\uff18\uff19") and invisible ones.
    """
    if text.isascii():  # nothing to undo
        return text.upper(), range(len(text))
    chars: list[str] = []
    origin: list[int] = []
    for i, c in enumerate(text):
        simple = _INVISIBLE if unicodedata.category(c) == "Cf" else unicodedata.normalize("NFKC", c)
        for s in simple.upper():  # can be more than one: "\ufb01" -> "FI"
            chars.append(s)
            origin.append(i)
    return "".join(chars), origin


def _compact(code: str) -> str:
    return re.sub(r"\W", "", code)


def _valid_iban(code: str) -> bool:
    """ISO 13616: country and check digits go last, letters become numbers, mod 97."""
    code = _compact(code)
    return int("".join(str(int(c, 36)) for c in code[4:] + code[:4])) % 97 == 1


def _valid_card(code: str) -> bool:
    """Luhn: double every second digit from the right and sum all the digits."""
    digits = [int(c) for c in reversed(_compact(code))]
    doubled = (sum(divmod(2 * d, 10)) for d in digits[1::2])
    return (sum(digits[::2]) + sum(doubled)) % 10 == 0


def _valid_tax_code(code: str) -> bool:
    code = _compact(code)
    total = 0
    for i, c in enumerate(code[:15]):
        value = int(c) if c.isdigit() else ord(c) - ord("A")
        if i % 2 == 0:  # 1st, 3rd, ... character
            value = _TAX_ODD[value] if c.isdigit() else _TAX_ODD_LETTERS[value]
        total += value
    return chr(ord("A") + total % 26) == code[15]


_CHECKED = (
    (_IBAN_RE, _valid_iban, "(IBAN hidden)"),
    (_TAX_CODE_RE, _valid_tax_code, "(tax code hidden)"),
    (_CARD_RE, _valid_card, "(card number hidden)"),
)
_CONTACTS = ((_EMAIL_RE, "(email hidden)"), (_PHONE_RE, "(phone hidden)"))


def mask_pii(text: str, settings: Settings) -> str:
    """Replace sensitive data with a label that says what was there."""
    simple, origin = _simplify(text)
    found = [
        (m.start(), m.end(), label)
        for pattern, is_valid, label in _CHECKED
        for m in pattern.finditer(simple)
        if is_valid(m[0])
    ]
    if settings.pii_mask_contacts:
        found += [
            (m.start(), m.end(), label)
            for pattern, label in _CONTACTS
            for m in pattern.finditer(simple)
        ]

    # Cut the ORIGINAL text, so everything else stays exactly as it was.
    parts: list[str] = []
    position = 0
    for start, end, label in sorted(found):
        start, end = origin[start], origin[end - 1] + 1
        if start >= position:
            parts += [text[position:start], label]
        position = max(position, end)  # overlapping finds: hide both
    return "".join([*parts, text[position:]])
