"""Splitting text into blocks (chunks) with overlap (Week 2).

Why do we need chunks?
An LLM and a semantic search engine work better on small, coherent pieces of
text, not on a whole document. So, when the user asks a question, we retrieve
only the 3-4 most relevant pieces instead of the entire PDF.

Why the overlap?
If we cut the text into clean blocks, an important sentence could end up split
between two blocks and no longer be retrievable as a whole. By making the end of
one block repeat at the start of the next, the idea stays intact in at least one.

Chosen strategy (simple and robust to start):
- we split **page by page**, so each chunk certainly belongs to one specific
  page (essential for citations);
- within each page we use a sliding window of ~`chunk_size` characters with
  `overlap` characters of overlap, trying to cut on a space so we don't split
  words.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.errors import DocumentTooComplexError
from app.services.extraction import ExtractedDocument


@dataclass
class Chunk:
    document_id: str
    index: int  # position of the chunk in the document (0, 1, 2, ...)
    text: str
    page_number: int
    char_start: int  # start offset within the page
    char_end: int  # end offset within the page


def _split_page(text: str, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Split the text of ONE page into (piece, start, end).

    Sliding window with overlap; tries to cut on whitespace so it does not split
    words in half. The offsets refer to the ORIGINAL text, so that
    `text[start:end] == piece` always holds.
    """
    n = len(text)
    # A cut too close to the start of the window would make the next window
    # barely advance: "aaaaa" + a very long word used to give "aaaaa", "aaaa",
    # "aaa"... So a cut must leave at least half of the normal step, otherwise we
    # cut the long word at chunk_size.
    min_step = max(1, (chunk_size - overlap) // 2)

    pieces: list[tuple[str, int, int]] = []
    start = n - len(text.lstrip())

    while start < n:
        end = min(start + chunk_size, n)

        if end < n:
            cut = end
            while cut > start and not text[cut].isspace():
                cut -= 1
            if cut - overlap >= start + min_step:
                end = cut

        window = text[start:end]
        piece = window.strip()
        if piece:
            piece_start = start + len(window) - len(window.lstrip())
            pieces.append((piece, piece_start, piece_start + len(piece)))

        if end >= n:
            break

        # The next block starts a bit earlier, to create the overlap.
        start = end - overlap

    return pieces


def chunk_document(
    document_id: str,
    extracted: ExtractedDocument,
    chunk_size: int,
    overlap: int,
    max_chunks: int | None = None,
) -> list[Chunk]:
    """Turn an extracted document into a list of numbered Chunks.

    Defensive validation: overlap must be smaller than chunk_size, otherwise the
    window would never advance (infinite loop). Raises DocumentTooComplexError
    when the document produces more than `max_chunks` chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    chunks: list[Chunk] = []
    index = 0
    for page in extracted.pages:
        for piece, c_start, c_end in _split_page(page.text, chunk_size, overlap):
            if max_chunks is not None and index >= max_chunks:
                raise DocumentTooComplexError(
                    f"The document produces too many text blocks. Limit: {max_chunks}."
                )
            chunks.append(
                Chunk(
                    document_id=document_id,
                    index=index,
                    text=piece,
                    page_number=page.page_number,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
            index += 1

    return chunks
