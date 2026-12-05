"""Thin wrapper around the Gemini API that always returns validated JSON.

Every helper in this package talks to the model only through `generate()`:
it sends a system prompt, a user prompt and a Pydantic schema, asks Gemini for
JSON that follows the schema and validates the answer. All calls are logged,
so the demo can show how many requests were made and how long they took.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional, Type, TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "gemini-3.5-flash-lite"
# used in this order if the chosen model is not available for the key (404 / not found)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3-flash-preview",
                   "gemini-2.5-flash-lite", "gemini-2.5-flash"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the model cannot be called or keeps returning invalid JSON."""


@dataclass
class CallRecord:
    name: str
    model: str
    seconds: float
    prompt_chars: int
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    attempts: int
    ok: bool
    error: str = ""


class BaseLLM:
    """Common logging for the real client and the offline test double."""

    model = "base"

    def __init__(self) -> None:
        self.calls: list[CallRecord] = []

    def log_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(c) for c in self.calls])

    def generate(self, system: str, user: str, schema: Type[T], name: str) -> T:
        raise NotImplementedError


class GeminiLLM(BaseLLM):
    """Gemini client with JSON mode, a simple rate limiter and retries.

    The free tier allows only a few requests per minute, so calls are spaced
    by `min_interval` seconds, and 429 / 503 answers are retried with a pause.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 min_interval: float = 4.5, max_retries: int = 4) -> None:
        super().__init__()
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError("Package google-genai is not installed: pip install google-genai") from exc
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set. See README, section 'API key'.")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.fallbacks = [m for m in FALLBACK_MODELS if m != self.model]
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last_call = 0.0

    def _config(self, system: str, schema: Type[BaseModel]):
        from google.genai import types
        try:
            return types.GenerateContentConfig(system_instruction=system,
                                               response_mime_type="application/json",
                                               response_schema=schema)
        except Exception:  # older or newer SDK without pydantic support
            return types.GenerateContentConfig(system_instruction=system,
                                               response_mime_type="application/json",
                                               response_json_schema=schema.model_json_schema())

    def _wait(self) -> None:
        pause = self.min_interval - (time.time() - self._last_call)
        if pause > 0:
            time.sleep(pause)
        self._last_call = time.time()

    @staticmethod
    def _retry_delay(message: str, attempt: int) -> Optional[float]:
        transient = any(code in message for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL"))
        if not transient:
            return None
        hint = re.search(r"retry[^0-9]{0,30}(\d+(?:\.\d+)?)s", message, re.IGNORECASE)
        return float(hint.group(1)) + 1 if hint else min(60.0, 10.0 * 2 ** attempt)

    def generate(self, system: str, user: str, schema: Type[T], name: str) -> T:
        config = self._config(system, schema)
        started = time.time()
        last_error = ""
        retried: list[str] = []
        for attempt in range(1, self.max_retries + 2):
            self._wait()
            try:
                response = self.client.models.generate_content(model=self.model, contents=user, config=config)
                result = schema.model_validate_json(response.text or "")
                usage = getattr(response, "usage_metadata", None)
                self.calls.append(CallRecord(
                    name, self.model, round(time.time() - started, 2), len(system) + len(user),
                    getattr(usage, "prompt_token_count", None), getattr(usage, "candidates_token_count", None),
                    attempt, True, "; ".join(retried)))
                return result
            except ValidationError as exc:
                last_error = f"invalid JSON: {exc.errors()[:2]}"
                retried.append(f"attempt {attempt}: invalid JSON")
                continue
            except Exception as exc:  # network and API errors
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                retried.append(f"attempt {attempt}: {type(exc).__name__} {str(exc)[:80]}")
                if ("404" in str(exc) or "NOT_FOUND" in str(exc)) and self.fallbacks:
                    print(f"Model {self.model} is not available, switching to {self.fallbacks[0]}")
                    self.model = self.fallbacks.pop(0)
                    continue
                delay = self._retry_delay(str(exc), attempt)
                if delay is None or attempt > self.max_retries:
                    break
                time.sleep(delay)
        self.calls.append(CallRecord(name, self.model, round(time.time() - started, 2), len(system) + len(user),
                                     None, None, attempt, False, last_error))
        raise LLMError(f"{name}: {last_error}")


class ScriptedLLM(BaseLLM):
    """Offline stand-in for tests: `responder(name, user_prompt)` returns a dict."""

    model = "scripted"

    def __init__(self, responder: Callable[[str, str], dict]) -> None:
        super().__init__()
        self.responder = responder
        self.prompts: list[tuple[str, str, str]] = []

    def generate(self, system: str, user: str, schema: Type[T], name: str) -> T:
        self.prompts.append((name, system, user))
        result = schema.model_validate(self.responder(name, user))
        self.calls.append(CallRecord(name, self.model, 0.0, len(system) + len(user), None, None, 1, True))
        return result
