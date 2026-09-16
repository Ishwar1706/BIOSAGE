"""
LLM provider wrapper.

Target model: Groq-hosted `openai/gpt-oss-120b`.

Two things this module exists to solve:

1. **Provider abstraction.** Model name and provider live in config; nothing
   downstream imports `langchain_groq` directly, so swapping to another
   provider is a one-file change.

2. **Robust JSON.** `gpt-oss-120b` is an open-weights reasoning model served
   through Groq.  It is good at following a JSON instruction but, like all
   such models, it sometimes wraps the object in prose, code fences, or an
   analysis preamble.  `chat_json()` strips fences, extracts the first
   balanced JSON object/array, and retries with an explicit repair prompt
   before giving up.  Never `json.loads()` a raw completion in this codebase.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from app.config import settings

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
# gpt-oss models can emit a channel/analysis preamble; strip it if present.
_ANALYSIS_RE = re.compile(r"<\|.*?\|>", re.DOTALL)


class LLMNotConfigured(RuntimeError):
    """Raised when no API key is present."""


@lru_cache(maxsize=1)
def get_llm():
    """Return a cached LangChain chat model bound to Groq."""
    if not settings.groq_api_key or settings.groq_api_key.startswith("gsk_replace"):
        raise LLMNotConfigured(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add a key "
            "from https://console.groq.com/keys"
        )
    from langchain_groq import ChatGroq  # lazy import keeps tests light

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=90,
        max_retries=2,
    )


def chat(system: str, user: str) -> str:
    """Single-shot completion returning raw text."""
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm()
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content if isinstance(response.content, str) else str(response.content)


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------
def _extract_balanced(text: str) -> str | None:
    """Return the first balanced {...} or [...] block in `text`.

    A plain regex cannot do this because JSON nests; we scan with a depth
    counter while respecting string literals and escapes.
    """
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth, in_string, escaped = 0, False, False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def parse_json_loose(text: str) -> Any:
    """Best-effort JSON parse of a model completion.

    Order of attempts: strip analysis channels -> direct parse -> fenced block
    -> first balanced block -> trailing-comma repair.
    """
    cleaned = _ANALYSIS_RE.sub("", text).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fenced = _FENCE_RE.search(cleaned)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            cleaned = fenced.group(1).strip()

    block = _extract_balanced(cleaned)
    if block:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            # Remove trailing commas, a very common model slip.
            repaired = re.sub(r",(\s*[}\]])", r"\1", block)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Could not extract JSON from model output:\n{text[:600]}")


JSON_SYSTEM_SUFFIX = (
    "\n\nOUTPUT RULES (non-negotiable):\n"
    "- Reply with ONE valid JSON value and nothing else.\n"
    "- No markdown fences, no commentary before or after, no explanation.\n"
    "- Use double quotes for all keys and string values.\n"
    "- Do not include trailing commas."
)


def chat_json(system: str, user: str, retries: int = 2) -> Any:
    """Completion that is guaranteed to return parsed JSON or raise.

    On a parse failure we re-prompt the model with its own broken output and
    ask for a repair — cheaper and more reliable than regenerating from
    scratch.
    """
    system_json = system + JSON_SYSTEM_SUFFIX
    last_raw, last_error = "", None

    for attempt in range(retries + 1):
        if attempt == 0:
            raw = chat(system_json, user)
        else:
            raw = chat(
                "You repair malformed JSON. Return only the corrected JSON value.",
                f"This text should have been valid JSON but failed to parse "
                f"({last_error}).\n\nFix it and return ONLY the JSON:\n\n{last_raw}",
            )
        last_raw = raw
        try:
            return parse_json_loose(raw)
        except ValueError as exc:
            last_error = exc

    raise ValueError(f"LLM did not return parseable JSON after {retries + 1} attempts")


def llm_available() -> bool:
    """Non-throwing probe used by the UI to show a status badge."""
    try:
        get_llm()
        return True
    except Exception:
        return False
