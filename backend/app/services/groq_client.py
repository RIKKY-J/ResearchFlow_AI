# Groq LLM API Client Service
"""Shared Groq JSON completion client with retries, markdown fence stripping, and token tracking."""

import json
import logging
import os
import time
from typing import Any, Dict, Tuple

logger = logging.getLogger("researchflow.groq")


class GroqClientError(Exception):
    """Raised when a Groq API call fails after exhausting retries."""


def is_groq_configured() -> bool:
    """Return True when a non-placeholder GROQ_API_KEY is present in the environment."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(api_key and api_key.lower() != "your_groq_api_key_here")


def strip_markdown_fences(text: str) -> str:
    """Strip surrounding ```json / ``` markdown code fences from an LLM response."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def parse_json_response(text: str) -> Dict[str, Any]:
    """Strip markdown fences and parse JSON object from an LLM response."""
    return json.loads(strip_markdown_fences(text))


def call_json_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.2,
    max_retries: int = 2,
) -> Tuple[str, int]:
    """
    Execute a Groq JSON-mode chat completion with retries and real token usage extraction.

    Returns (stripped_json_content, total_tokens).
    Raises GroqClientError if GROQ_API_KEY is missing or all retries fail.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.lower() == "your_groq_api_key_here":
        raise GroqClientError("GROQ_API_KEY is not configured.")

    from groq import Groq

    client = Groq(api_key=api_key)
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            raw_content = response.choices[0].message.content or ""
            content = strip_markdown_fences(raw_content)

            usage = getattr(response, "usage", None)
            total_tokens = getattr(usage, "total_tokens", None) if usage is not None else None
            tokens_used = int(total_tokens) if total_tokens is not None else len(content.split()) * 2
            return content, tokens_used
        except Exception as err:
            last_err = err
            logger.warning(
                f"[GroqClient] Attempt {attempt + 1}/{max_retries + 1} failed for model '{model}': {err}"
            )
            if attempt < max_retries:
                time.sleep(0.5 * (2 ** attempt))

    raise GroqClientError(f"Groq API call failed after {max_retries + 1} attempts: {last_err}") from last_err
