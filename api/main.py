"""Read-only REST API over SayDo's data, plus the Ask SayDo endpoint.

Run with ``make api`` (or ``saydo api``); interactive docs at /docs.
"""

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from agents.ask import ask
from core.db import Store
from core.llm import LLM, GeminiLLM, LLMError
from core.schemas import AskResult

app = FastAPI(
    title="SayDo API",
    description="Promises made on Indian earnings calls, and whether they were kept. "
    "Research and education only; not investment advice.",
    version="0.1.0",
)


@lru_cache
def get_store() -> Store:
    return Store.from_settings()


StoreDep = Annotated[Store, Depends(get_store)]


def get_llm(store: StoreDep) -> LLM:
    try:
        return GeminiLLM(store=store)
    except LLMError as exc:
        raise HTTPException(503, str(exc)) from exc


LLMDep = Annotated[LLM, Depends(get_llm)]


class AskRequest(BaseModel):
    company: str
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/leaderboard")
def leaderboard(store: StoreDep) -> list[dict]:
    return store.leaderboard()


@app.get("/companies/{symbol}")
def company(symbol: str, store: StoreDep) -> dict:
    found = store.get_company(symbol.upper())
    if not found:
        raise HTTPException(404, f"unknown company {symbol}")
    score = store.get_score(found.symbol)
    return {
        **found.model_dump(),
        "score": score.model_dump(mode="json") if score else None,
        "documents": [
            d.model_dump(mode="json", exclude={"pages"}) for d in store.list_documents(found.symbol)
        ],
    }


@app.get("/companies/{symbol}/promises")
def promises(
    symbol: str,
    store: StoreDep,
    status: Literal["kept", "missed", "partially_kept", "pending"] | None = None,
) -> list[dict]:
    rows = store.promises_with_verdicts(symbol.upper())
    if status:
        rows = [
            r for r in rows if (r["verdict"]["status"] if r["verdict"] else "pending") == status
        ]
    return rows


@app.post("/ask")
def ask_saydo(req: AskRequest, store: StoreDep, llm: LLMDep) -> AskResult:
    try:
        return ask(store, llm, req.company.upper(), req.question)
    except LLMError as exc:
        raise HTTPException(503, f"the model is unavailable: {exc}") from exc
