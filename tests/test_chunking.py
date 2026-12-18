"""Unit tests for the chunking logic (without PDFs).

We verify the properties that matter for a good RAG: each chunk knows which page
it came from, indices are progressive, and there is real overlap between
consecutive blocks of the same page.
"""

import pytest

from app.errors import DocumentTooComplexError
from app.services.chunking import chunk_document
from app.services.extraction import ExtractedDocument, PageText


def _extracted(*pages_text: str) -> ExtractedDocument:
    pages = [PageText(page_number=i, text=t) for i, t in enumerate(pages_text, start=1)]
    return ExtractedDocument(pages=pages)


def test_chunk_keeps_page_and_indices():
    extracted = _extracted("a" * 250, "b" * 120)
    chunks = chunk_document("doc", extracted, chunk_size=100, overlap=20)

    # Progressive indices with no gaps.
    assert [c.index for c in chunks] == list(range(len(chunks)))

    # Each chunk knows its page; pages are only 1 and 2.
    assert {c.page_number for c in chunks} == {1, 2}

    # All page-1 chunks come before the page-2 ones.
    page_numbers = [c.page_number for c in chunks]
    assert page_numbers == sorted(page_numbers)


def test_overlap_between_consecutive_blocks():
    extracted = _extracted("a" * 250)
    chunks = chunk_document("doc", extracted, chunk_size=100, overlap=20)

    assert len(chunks) >= 2
    # The next block starts 20 characters BEFORE the end of the previous one.
    assert chunks[1].char_start == chunks[0].char_end - 20


def test_empty_text_produces_no_chunks():
    extracted = _extracted("   ", "")
    chunks = chunk_document("doc", extracted, chunk_size=100, overlap=20)
    assert chunks == []


def test_invalid_overlap_raises():
    extracted = _extracted("text")
    # overlap >= chunk_size would make the window never advance (infinite loop).
    with pytest.raises(ValueError):
        chunk_document("doc", extracted, chunk_size=100, overlap=100)


def test_does_not_split_words_when_possible():
    # Text with spaces: the cut should land on a space, not mid-word.
    text = "word " * 40  # ~200 characters, with regular spaces
    extracted = _extracted(text.strip())
    chunks = chunk_document("doc", extracted, chunk_size=50, overlap=10)

    # No chunk should start or end by splitting "word".
    for c in chunks[:-1]:
        assert not c.text.endswith("wo")
        assert not c.text.endswith("wor")


def _pieces(text: str, size: int = 100, overlap: int = 20) -> list[str]:
    return [c.text for c in chunk_document("doc", _extracted(text), size, overlap)]


@pytest.mark.parametrize("first_word", [1, 5, 19, 20, 21, 40])
def test_long_token_does_not_produce_degenerate_chunks(first_word):
    """A space near the start + a token longer than the window used to yield
    "aaaaa", "aaaa", "aaa"... advancing one character at a time."""
    text = "a" * first_word + " " + "b" * 300
    pieces = _pieces(text)
    # Every step advances by at least half of (size - overlap).
    assert len(pieces) <= len(text) // 40 + 1
    assert all(len(p) >= 20 for p in pieces[1:])


@pytest.mark.parametrize("space", [" ", "\n", "\t", "\r\n"])
def test_cuts_on_any_whitespace(space):
    pieces = _pieces(space.join(["word"] * 80), size=50, overlap=0)
    assert len(pieces) > 1
    assert all(set(p.split()) == {"word"} for p in pieces)


def test_offsets_point_into_the_original_page_text():
    text = "\n\n   " + "lorem ipsum\n dolor   sit\tamet " * 20 + "\n  "
    chunks = chunk_document("doc", _extracted(text), chunk_size=60, overlap=15)
    assert len(chunks) > 3
    for c in chunks:
        assert text[c.char_start : c.char_end] == c.text


def test_no_text_is_lost():
    text = ("short " * 10 + "x" * 130 + "\n") * 5
    covered = set()
    for c in chunk_document("doc", _extracted(text), chunk_size=50, overlap=10):
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


def test_too_many_chunks_are_refused():
    with pytest.raises(DocumentTooComplexError):
        chunk_document("doc", _extracted("word " * 500), 50, 10, max_chunks=5)
