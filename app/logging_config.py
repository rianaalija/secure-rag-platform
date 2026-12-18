"""Logging setup and structured audit events.

Security events (401, 429, uploads, database problems) are written as one JSON
object per line, so they can be filtered by field. `json.dumps` also escapes
newlines, so a value chosen by a client (e.g. a file name) cannot forge a fake
log line.

Never log API keys, questions, answers or document text: logs are kept longer
and read by more people than the data itself.
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger("secure_rag")


def configure_logging() -> None:
    """Attach a handler to the `secure_rag` logger (once).

    Without this, Python's root logger drops everything below WARNING and
    prints the rest with no timestamp.
    """
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)


def audit(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    """Write one structured event."""
    logger.log(level, json.dumps({"event": event, **fields}, default=str))
