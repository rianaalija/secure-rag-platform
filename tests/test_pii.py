"""Sensitive data in results and logs (Week 5 step 5). No LLM, no database.

Every code below is a published example or made up: none belongs to a person.
"""

import logging

import pytest

from app import db
from app.config import Settings
from app.logging_config import configure_logging
from app.routers import search as search_router
from app.routers import upload as upload_router
from app.services.chunking import Chunk
from app.services.extraction import ExtractedDocument
from app.services.pii import mask_pii
from tests.test_rag import _hit, fake_pipeline  # noqa: F401  (fixture)

IBAN = "DE89 3704 0044 0532 0130 00"


def _mask(text: str, contacts: bool = False) -> str:
    return mask_pii(text, Settings(pii_mask_contacts=contacts))


@pytest.mark.parametrize(
    "code,label",
    [
        (IBAN, "(IBAN hidden)"),
        ("DE89370400440532013000", "(IBAN hidden)"),
        ("de89-3704-0044-0532-0130-00", "(IBAN hidden)"),
        ("IT60X0542811101000000123456", "(IBAN hidden)"),
        ("IT60 X054 2811\n1010 0000 0123 456", "(IBAN hidden)"),  # wrapped line
        ("GB82 WEST 1234 5698 7654 32", "(IBAN hidden)"),
        ("4111 1111 1111 1111", "(card number hidden)"),
        ("5555-5555-5555-4444", "(card number hidden)"),
        ("378282246310005", "(card number hidden)"),
        ("RSSMRA85T10A562S", "(tax code hidden)"),
        ("rssmra85t10a562s", "(tax code hidden)"),
    ],
)
def test_high_risk_codes_are_always_hidden(code, label):
    assert _mask(f"Pay to {code} Bank of Examples.") == f"Pay to {label} Bank of Examples."
    assert _mask(f"({code}), then") == f"({label}), then"


@pytest.mark.parametrize(
    "text",
    [
        "DE89 3704 0044 0532 0130 01",  # wrong check digits
        "4111 1111 1111 1112",
        "RSSMRA85T10A562X",
        "ISBN 978-3-16-148410-0",
        "Order 4111111111111111999 and code 12345678901234567890",
        "Module WIB56, 5 ECTS, 60 Hours, 90 Hours, 2026-12-19, page 1 2 3 4 5 6 7 8",
        "See [1] and [2, 3].",
    ],
)
def test_ordinary_numbers_are_untouched(text):
    assert _mask(text) == text
    assert _mask(text, contacts=True) == text


@pytest.mark.parametrize("sep", [".", "  ", " . ", "/", "\u2011", "\u2013", "\u00a0", "\u200b", "\n"])
@pytest.mark.parametrize(
    "groups,label",
    [
        (IBAN.split(), "(IBAN hidden)"),
        (["4111", "1111", "1111", "1111"], "(card number hidden)"),
        (["3782", "822463", "10005"], "(card number hidden)"),
        (["RSS", "MRA", "85T10", "A562S"], "(tax code hidden)"),
    ],
)
def test_unusual_separators_do_not_reveal_a_code(sep, groups, label):
    assert _mask(f"Pay to {sep.join(groups)} now") == f"Pay to {label} now"


def test_look_alike_characters_do_not_reveal_a_code():
    fullwidth = "".join(chr(ord(c) + 0xFEE0) for c in "DE89370400440532013000")
    assert _mask(f"Pay \u201c{fullwidth}\u201d now") == "Pay \u201c(IBAN hidden)\u201d now"
    assert _mask("DE89 3704\u00ad 0044 0532 0130 00") == "(IBAN hidden)"  # soft hyphen


@pytest.mark.parametrize("text", ["Caf\u00e9 \ufb01ne \u2460 \u00df \uff21\u200b x\u00b2", "RSSMRA85T10A56\u01302S \u0130\u0131\u017f"])
def test_text_around_is_returned_exactly_as_it_was(text):
    """The simplified copy is only for searching: it must never be returned."""
    assert _mask(text) == text
    assert _mask(f"{text} {IBAN} {text}") == f"{text} (IBAN hidden) {text}"


def test_tables_of_numbers_are_untouched():
    """A card has one check digit: 1 random number in 10 passes it, so loose
    separators are accepted only between the usual groups."""
    for text in ("4.1 1.1 1.1 1.1 1.1 1.1 1.1 1.1", "41.11 11.11 11.11 11.11"):
        assert _mask(text) == text


def test_contacts_are_hidden_only_on_request():
    text = "Write to anna.rossi+uni@mail.example.org or call +49 7121 271-0000 or 0721 123 4567."
    assert _mask(text) == text
    assert _mask(text, contacts=True) == (
        "Write to (email hidden) or call (phone hidden) or (phone hidden)."
    )


# ------------------------------------------------------------ every way out


def test_ask_hides_data_from_the_model_and_from_the_citation(client, fake_pipeline):  # noqa: F811
    fake_pipeline["hits"] = [_hit(1, 0.9, f"The fee goes to {IBAN}.")]
    fake_pipeline["reply"] = "To (IBAN hidden) [1]."
    res = client.post("/ask", json={"question": "Where do I pay?"})
    prompt = fake_pipeline["llm_calls"][0][1]["content"]
    assert "0532" not in prompt and "(IBAN hidden)" in prompt
    assert res.json()["citations"][0]["snippet"] == "The fee goes to (IBAN hidden)."


def test_search_hides_data(client, monkeypatch):
    monkeypatch.setattr(search_router, "embed_query", lambda q, s: None)
    monkeypatch.setattr(db, "search_similar", lambda *a, **k: [_hit(1, 0.9, f"Pay {IBAN}.")])
    assert client.get("/search", params={"q": "x"}).json()["results"][0]["text"] == (
        "Pay (IBAN hidden)."
    )


def test_chunks_hides_data(client, monkeypatch):
    chunk = Chunk("a" * 32, 0, f"Pay {IBAN}.", 1, 0, 32)
    monkeypatch.setattr(db, "document_owned_by", lambda *a: True)
    monkeypatch.setattr(
        upload_router, "load_chunks", lambda d, s: (ExtractedDocument(pages=[]), [chunk])
    )
    body = client.get("/documents/" + "a" * 32 + "/chunks").json()
    assert body["chunks"][0]["text"] == "Pay (IBAN hidden)."


# ------------------------------------------------------------ logs


def test_questions_do_not_reach_the_access_log(caplog):
    """uvicorn logs the whole address, and /search has the question in it."""
    configure_logging()
    configure_logging()  # starting twice must not matter
    access = logging.getLogger("uvicorn.access")
    caplog.set_level(logging.INFO, logger="uvicorn.access")
    access.addHandler(caplog.handler)
    try:
        # The exact call uvicorn makes.
        access.info(
            '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/search?q=my+secret", "1.1", 200
        )
    finally:
        access.removeHandler(caplog.handler)
    assert "my+secret" not in caplog.text
    assert '"GET /search HTTP/1.1" 200' in caplog.text
