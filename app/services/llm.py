"""Talking to the language model (Week 4).

The model runs locally with Ollama (https://ollama.com): a small server on
http://127.0.0.1:11434 that loads open models (Llama, Qwen, Mistral, ...) and
answers over a simple HTTP API. Nothing leaves the machine.

This module knows nothing about RAG: it sends a list of chat messages and
returns the model's text. The RAG logic (prompt, sources, citations) lives in
`app/services/rag.py`, so the model or the backend can change without touching it.

Useful Ollama commands:
    ollama serve            start the server (the desktop app starts it too)
    ollama list             models already downloaded
    ollama pull <model>     download a model
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.errors import LLMUnavailableError

logger = logging.getLogger("secure_rag")

# Some models (e.g. Qwen3 "thinking" variants) write their reasoning between
# <think> tags before the answer. We only want the answer. `|$`: if the output
# was cut off while still reasoning, the tag is never closed.
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)

# One HTTP client for the whole process: it keeps the connection to Ollama open
# between questions. httpx.Client can be used by many threads.
_client: httpx.Client | None = None
_client_lock = threading.Lock()


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client()
        return _client


def close_client() -> None:
    """Close the HTTP client (application shutdown). The next call reopens it."""
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None


@dataclass
class LLMReply:
    text: str
    model: str
    output_tokens: int  # tokens the model generated
    seconds: float  # total time spent by the model (load + prompt + answer)


def chat(messages: list[dict[str, str]], settings: Settings) -> LLMReply:
    """Send chat messages ({"role", "content"}) to the model and return its reply.

    Raises LLMUnavailableError when the model cannot answer, with a message that
    says how to fix it.
    """
    if settings.llm_backend != "ollama":  # only backend for now; see config.py
        raise LLMUnavailableError(f"Unsupported LLM backend: {settings.llm_backend}")

    url = settings.ollama_base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": False,  # one complete JSON reply instead of a token stream
        "options": {
            "temperature": settings.llm_temperature,
            "num_ctx": settings.llm_context_tokens,
            "num_predict": settings.llm_max_output_tokens,
        },
    }

    try:
        response = _get_client().post(url, json=payload, timeout=settings.llm_timeout_s)
    except httpx.ConnectError as exc:
        raise LLMUnavailableError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. "
            "Is it running? Start it with `ollama serve`."
        ) from exc
    except httpx.TimeoutException as exc:
        raise LLMUnavailableError(
            f"The model did not answer within {settings.llm_timeout_s:.0f} s."
        ) from exc
    except httpx.HTTPError as exc:
        logger.error("Error talking to Ollama", exc_info=exc)
        raise LLMUnavailableError("Error talking to Ollama.") from exc

    if response.status_code == 404:
        raise LLMUnavailableError(
            f"Model '{settings.llm_model}' is not available in Ollama. "
            f"Download it with `ollama pull {settings.llm_model}`."
        )
    if response.status_code != 200:
        logger.error("Ollama returned HTTP %s: %s", response.status_code, response.text[:500])
        raise LLMUnavailableError(f"Ollama returned HTTP {response.status_code}.")

    data = response.json()
    if data.get("done_reason") == "length":
        logger.warning("Answer cut at LLM_MAX_OUTPUT_TOKENS=%d", settings.llm_max_output_tokens)
    # Newer Ollama versions put the reasoning in a separate `message.thinking`
    # field. We ignore it on purpose: if `content` is empty there is no answer, and
    # the reasoning must not be shown as if it were one.
    content = (data.get("message") or {}).get("content") or ""
    text = _THINK_RE.sub("", content).strip()
    return LLMReply(
        text=text,
        model=data.get("model", settings.llm_model),
        output_tokens=int(data.get("eval_count", 0)),
        seconds=data.get("total_duration", 0) / 1e9,  # Ollama reports nanoseconds
    )
