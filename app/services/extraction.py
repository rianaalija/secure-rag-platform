"""Extracting text from a PDF, page by page (Week 2).

We use PyMuPDF (imported as `pymupdf`, historically also known as `fitz`).
We extract the text *keeping the page number*: we will need it later for
citations ("this answer comes from page 7").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

try:  # the modern name is `pymupdf`; older versions use `fitz`
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore

from app.config import Settings
from app.errors import AppError, CorruptedFileError, DocumentTooComplexError

logger = logging.getLogger("secure_rag")


@dataclass
class PageText:
    """The text of a single page."""

    page_number: int  # 1-based: the first page is 1, not 0
    text: str


@dataclass
class ExtractedDocument:
    """Extraction result: all pages + the PDF metadata."""

    pages: list[PageText]
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)


def _clean(text: str) -> str:
    """Remove what Postgres cannot store in a TEXT column: NUL characters and
    broken Unicode (lone surrogates), both found in malformed PDFs."""
    return text.replace("\x00", " ").encode("utf-8", "replace").decode("utf-8")


def extract_text(pdf_path: Path, settings: Settings) -> ExtractedDocument:
    """Open a PDF and extract the text of each page.

    Raises CorruptedFileError if the file cannot be read as a PDF, and
    DocumentTooComplexError if it expands beyond the configured limits. The
    limits are checked BEFORE and DURING the extraction: checking at the end
    would protect nothing, the work would already be done.
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:  # unreadable file / not a real PDF
        # The library's message contains the path on our disk: log it, do not
        # send it to the client.
        logger.warning("Cannot open PDF %s: %s", pdf_path.name, exc)
        raise CorruptedFileError("Unable to open the PDF.") from exc

    try:
        if doc.needs_pass:
            raise CorruptedFileError("The PDF is password-protected.")
        if doc.page_count > settings.max_pdf_pages:
            raise DocumentTooComplexError(
                f"The PDF has too many pages. Limit: {settings.max_pdf_pages}."
            )

        pages: list[PageText] = []
        total_chars = 0
        for i, page in enumerate(doc, start=1):
            # get_text("text") returns the "flat" text of the page,
            # in the reading order reconstructed by PyMuPDF.
            text = _clean(page.get_text("text"))
            total_chars += len(text)
            if total_chars > settings.max_extracted_chars:
                raise DocumentTooComplexError(
                    f"The PDF contains too much text. Limit: {settings.max_extracted_chars} characters."
                )
            pages.append(PageText(page_number=i, text=text))

        # doc.metadata is a dict with author, title, etc. (may be empty).
        metadata = dict(doc.metadata or {})
    except AppError:
        raise
    except Exception as exc:  # damaged pages
        logger.warning("Cannot read PDF %s: %s", pdf_path.name, exc)
        raise CorruptedFileError("Unable to read the PDF.") from exc
    finally:
        doc.close()  # always close the file, even on error

    return ExtractedDocument(pages=pages, metadata=metadata)
