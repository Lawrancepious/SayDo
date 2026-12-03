"""GeminiLLM routing, fallback and caching, with the Google client stubbed out."""

from types import SimpleNamespace

import pytest
from google.genai import errors

from core.llm import GeminiLLM, LLMError
from core.schemas import AskResult


class StubModels:
    def __init__(self, behaviour):
        self.behaviour = behaviour  # model name -> response text or an exception
        self.calls: list[str] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome
        usage = SimpleNamespace(
            prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=0
        )
        return SimpleNamespace(text=outcome, usage_metadata=usage)


def make_llm(settings, store, behaviour) -> tuple[GeminiLLM, StubModels]:
    llm = GeminiLLM(settings, store)
    stub = StubModels(behaviour)
    llm.client = SimpleNamespace(models=stub)
    return llm, stub


def call(llm, task="ask", prompt="q"):
    return llm.structured(task=task, system="s", prompt=prompt, schema=AskResult)


OK = '{"answer": "fine", "cited_promise_ids": []}'


def test_routes_by_task_and_caches(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    llm, stub = make_llm(settings, store, {lite: OK, flash: OK})

    first = call(llm, task="ask")
    assert first.data.answer == "fine" and first.model == lite and not first.cached
    second = call(llm, task="ask")
    assert second.cached and stub.calls == [lite]

    call(llm, task="extract")
    assert stub.calls == [lite, flash]
    logged = list(store.db.llm_calls.find({"cached": False}))
    assert len(logged) == 2 and all(c["cost_usd"] > 0 for c in logged)


def test_falls_back_on_quota_errors(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    quota = errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    llm, stub = make_llm(settings, store, {lite: quota, flash: OK})
    result = call(llm, task="ask")
    assert result.model == flash and stub.calls == [lite, flash]


def test_falls_back_on_malformed_output(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    llm, _ = make_llm(settings, store, {lite: '{"wrong": 1}', flash: OK})
    assert call(llm).model == flash


def test_auth_errors_do_not_fall_back(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    denied = errors.APIError(403, {"error": {"message": "denied", "status": "PERMISSION_DENIED"}})
    llm, stub = make_llm(settings, store, {lite: denied, flash: OK})
    with pytest.raises(LLMError):
        call(llm)
    assert stub.calls == [lite]


def test_requires_api_key(settings, store):
    with pytest.raises(LLMError):
        GeminiLLM(settings.model_copy(update={"gemini_api_key": None}), store)


DAILY_QUOTA = errors.APIError(
    429,
    {"error": {"message": "quota GenerateRequestsPerDayPerProjectPerModel-FreeTier",
               "status": "RESOURCE_EXHAUSTED"}},
)  # fmt: skip


def test_extraction_never_falls_back_to_lite(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    llm, stub = make_llm(settings, store, {flash: DAILY_QUOTA, lite: OK})
    with pytest.raises(LLMError):
        call(llm, task="extract")
    assert stub.calls == [flash]  # no Flash-Lite call, so the transcript stays unextracted


def test_daily_quota_is_not_retried(settings, store):
    lite, flash = settings.gemini_model_lite, settings.gemini_model_flash
    settings = settings.model_copy(update={"llm_max_retries": 4})
    llm, stub = make_llm(settings, store, {lite: DAILY_QUOTA, flash: OK})
    assert call(llm, task="ask").model == flash
    assert stub.calls == [lite, flash]  # one attempt on the exhausted model, then fall back
