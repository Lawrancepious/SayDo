"""Gemini client: model routing, fallback, response caching and usage logging.

Every call asks for JSON that matches a Pydantic schema and validates the reply
before returning it. Replies are cached in MongoDB keyed by (model, prompt,
attachments, schema), so re-running the pipeline never pays for the same call twice.
"""

import hashlib
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from core.config import Settings, get_settings
from core.db import Store

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
Tier = Literal["flash", "lite"]

# The model each task starts on. Extraction needs the stronger model; verification
# and Q&A start on Flash-Lite and the caller escalates when confidence is low.
TASK_TIER: dict[str, Tier] = {"extract": "flash", "verify": "lite", "ask": "lite"}
# Tasks that must not fall back to the other model. Flash-Lite returns near-empty promise
# lists for whole transcripts, and a transcript marked done is never re-read; better to
# fail and let the next run retry on Flash.
NO_FALLBACK = {"extract"}
_RETRYABLE = {429, 500, 502, 503, 504}


def _is_daily_quota(exc: Exception) -> bool:
    """A per-day quota won't reset for hours, so retrying in seconds is pointless."""
    return getattr(exc, "code", None) == 429 and "PerDay" in str(exc)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse(Generic[T]):
    data: T
    model: str
    cached: bool


class LLM(Protocol):
    def structured(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: type[T],
        pdfs: Sequence[bytes] = (),
        tier: Tier | None = None,
        doc_id: str | None = None,
    ) -> LLMResponse[T]: ...


def _other(tier: Tier) -> Tier:
    return "lite" if tier == "flash" else "flash"


class GeminiLLM:
    def __init__(self, settings: Settings | None = None, store: Store | None = None):
        from google import genai

        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=self.settings.gemini_api_key)
        self.store = store
        self._last_call = 0.0

    def model_for(self, tier: Tier) -> str:
        s = self.settings
        return s.gemini_model_flash if tier == "flash" else s.gemini_model_lite

    def cost_usd(self, tier: Tier, tokens_in: int, tokens_out: int) -> float:
        s = self.settings
        p_in, p_out = (
            (s.price_flash_in, s.price_flash_out)
            if tier == "flash"
            else (s.price_lite_in, s.price_lite_out)
        )
        return (tokens_in * p_in + tokens_out * p_out) / 1_000_000

    def structured(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: type[T],
        pdfs: Sequence[bytes] = (),
        tier: Tier | None = None,
        doc_id: str | None = None,
    ) -> LLMResponse[T]:
        first = tier or TASK_TIER.get(task, "flash")
        errors: list[str] = []
        # Try the routed model, then fall back to the other one (quotas are per model,
        # and a malformed reply from one model is often fine from the other).
        tiers = (first,) if task in NO_FALLBACK else (first, _other(first))
        for t in tiers:
            try:
                return self._call(t, task, system, prompt, schema, pdfs, doc_id)
            except (ValidationError, ValueError, _Retryable) as exc:
                log.warning("%s on %s failed: %s", task, self.model_for(t), exc)
                errors.append(f"{self.model_for(t)}: {exc}")
        raise LLMError(f"{task} failed on all models: {'; '.join(errors)}")

    # ------------------------------------------------------------------ internals
    def _cache_key(self, model: str, system: str, prompt: str, schema: type, pdfs) -> str:
        h = hashlib.sha256()
        for part in (model, system, prompt, json.dumps(schema.model_json_schema(), sort_keys=True)):
            h.update(part.encode())
            h.update(b"\0")
        for pdf in pdfs:
            h.update(hashlib.sha256(pdf).digest())
        return h.hexdigest()

    def _throttle(self) -> None:
        wait = self.settings.llm_min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _call(self, tier, task, system, prompt, schema, pdfs, doc_id) -> LLMResponse:
        from google.genai import errors as genai_errors
        from google.genai import types

        model = self.model_for(tier)
        key = self._cache_key(model, system, prompt, schema, pdfs)
        if self.store and (hit := self.store.cache_get(key)):
            self.store.log_llm_call(
                task=task, model=model, doc_id=doc_id, cached=True, tokens_in=0, tokens_out=0,
                cost_usd=0.0,
            )  # fmt: skip
            return LLMResponse(schema.model_validate_json(hit), model, cached=True)

        contents: list = [types.Part.from_bytes(data=b, mime_type="application/pdf") for b in pdfs]
        contents.append(prompt)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )

        retries = self.settings.llm_max_retries
        for attempt in range(retries):
            self._throttle()
            try:
                resp = self.client.models.generate_content(
                    model=model, contents=contents, config=config
                )
                break
            except genai_errors.APIError as exc:
                if exc.code not in _RETRYABLE:
                    raise LLMError(f"{model}: {exc}") from exc
                if attempt == retries - 1 or _is_daily_quota(exc):
                    raise _Retryable(str(exc)) from exc
                delay = min(60, 5 * 2**attempt)
                log.info("%s returned %s, retrying in %ss", model, exc.code, delay)
                time.sleep(delay)

        text = resp.text
        if not text:
            raise ValueError("empty response (possibly blocked)")
        data = schema.model_validate_json(text)

        usage = resp.usage_metadata
        tokens_in = (usage.prompt_token_count or 0) if usage else 0
        tokens_out = (
            ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0))
            if usage
            else 0
        )
        if self.store:
            self.store.cache_set(key, text, model)
            self.store.log_llm_call(
                task=task, model=model, doc_id=doc_id, cached=False, tokens_in=tokens_in,
                tokens_out=tokens_out, cost_usd=self.cost_usd(tier, tokens_in, tokens_out),
            )  # fmt: skip
        return LLMResponse(data, model, cached=False)


class _Retryable(Exception):
    """A transient API error that survived all retries; the caller falls back to another model."""
