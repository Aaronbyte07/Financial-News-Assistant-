"""LLM providers behind one small interface.

* ``AnthropicClient`` calls the Claude Messages API and asks for output that
  matches a JSON schema (``output_config.format``).
* ``OpenAICompatibleClient`` calls any OpenAI-style ``/chat/completions``
  endpoint (OpenAI, Azure OpenAI, or a local server such as Ollama) in JSON mode.

Plain HTTP via ``requests`` keeps dependencies small and makes the calls easy
to read and to mock in tests. Keys come from environment variables or
Streamlit secrets only; they are never logged or written to output.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_ANTHROPIC_VERSION = "2026-10-21"
TIMEOUT = 90


class LLMError(RuntimeError):
    """Provider or parsing failure; message is safe to show (no secrets)."""


class LLMClient(Protocol):
    provider: str
    model: str

    def complete_json(self, system: str, user: str, schema: dict) -> str: ...


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from model text, tolerating code fences or a
    sentence before/after the object."""
    if not text or not text.strip():
        raise LLMError("The model returned an empty response.")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("The model did not return JSON.") from None
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"The model returned malformed JSON ({exc.msg}).") from None
    if not isinstance(obj, dict):
        raise LLMError("The model returned JSON that is not an object.")
    return obj


def _post(session, url: str, headers: dict, body: dict) -> dict:
    import requests

    http = session or requests
    try:
        resp = http.post(url, headers=headers, json=body, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise LLMError(f"Could not reach the model provider ({exc.__class__.__name__}).") from exc
    if resp.status_code == 401:
        raise LLMError("The API key was rejected (HTTP 401). Check the key.")
    if resp.status_code == 429:
        raise LLMError("Rate limited by the provider (HTTP 429). Try again shortly.")
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except Exception:
            pass
        raise LLMError(f"Provider error HTTP {resp.status_code}. {detail}".strip())
    try:
        return resp.json()
    except ValueError as exc:
        raise LLMError("Provider returned a non-JSON response.") from exc


@dataclass
class AnthropicClient:
    api_key: str
    model: str = DEFAULT_ANTHROPIC_MODEL
    api_version: str = DEFAULT_ANTHROPIC_VERSION
    max_tokens: int = 4000
    session: object = None
    provider: str = "anthropic"

    def complete_json(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
            "content-type": "application/json",
        }
        data = _post(self.session, ANTHROPIC_URL, headers, body)
        if data.get("stop_reason") == "max_tokens":
            raise LLMError("The response was cut off (max_tokens). Try a shorter article.")
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "".join(parts)


@dataclass
class OpenAICompatibleClient:
    api_key: str
    model: str
    base_url: str = "https://api.openai.com/v1"
    session: object = None
    provider: str = "openai-compatible"

    def complete_json(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system + "\n\nReturn one JSON object matching this JSON schema:\n"
                 + json.dumps(schema)},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = _post(self.session, self.base_url.rstrip("/") + "/chat/completions", headers, body)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Unexpected response shape from the provider.") from exc


def client_from_env(env: dict | None = None) -> LLMClient | None:
    """Build a client from configuration, or return None for demo mode.

    LLM_PROVIDER = anthropic (default) | openai | demo
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, ANTHROPIC_VERSION
    OPENAI_API_KEY, OPENAI_MODEL (required), OPENAI_BASE_URL
    """
    env = dict(os.environ if env is None else env)
    provider = env.get("LLM_PROVIDER", "anthropic").strip().lower()
    if provider == "demo":
        return None
    if provider == "anthropic":
        key = env.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            return None
        return AnthropicClient(
            api_key=key,
            model=env.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
            api_version=env.get("ANTHROPIC_VERSION", DEFAULT_ANTHROPIC_VERSION),
        )
    if provider in ("openai", "openai-compatible"):
        key = env.get("OPENAI_API_KEY", "").strip()
        model = env.get("OPENAI_MODEL", "").strip()
        if not key:
            return None
        if not model:
            raise LLMError("Set OPENAI_MODEL to the model name to use with the OpenAI-compatible provider.")
        return OpenAICompatibleClient(
            api_key=key, model=model, base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use anthropic, openai or demo.")
