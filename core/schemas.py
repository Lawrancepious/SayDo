"""Pydantic models for everything SayDo stores or asks the LLM to produce."""

import hashlib
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["kept", "missed", "partially_kept", "pending"]
DocKind = Literal["transcript", "results"]
RESOLVED: tuple[Status, ...] = ("kept", "missed", "partially_kept")


def utcnow() -> datetime:
    return datetime.now(UTC)


def make_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- stored


class Company(BaseModel):
    symbol: str
    name: str
    sector: str | None = None
    bse_code: str | None = None


class Document(BaseModel):
    """A transcript or quarterly-results filing, stored as text pages."""

    id: str
    company: str
    kind: DocKind
    quarter: str  # quarter the document reports on, e.g. "Q2 FY26"
    title: str
    source_url: str
    filed_on: date | None = None
    sha256: str
    pages: list[str]
    needs_pdf: bool = False  # little extractable text: send the PDF itself to the LLM
    extracted: bool = False  # promise extraction done (transcripts only)
    fetched_at: datetime = Field(default_factory=utcnow)


class Reiteration(BaseModel):
    quarter: str  # call on which the promise was repeated
    speaker: str
    quote: str
    page: int
    doc_id: str
    source_url: str


class Promise(BaseModel):
    id: str
    company: str
    quarter_made: str  # e.g. "Q1 FY26"
    speaker: str  # e.g. "CFO"
    metric: str  # e.g. "EBITDA margin"
    target: str  # e.g. "20%"
    deadline: str  # as stated, e.g. "Q3 FY26" or "next fiscal year"
    deadline_quarter: str  # normalised quarter by which the promise falls due
    deadline_inferred: bool = False  # True when no deadline was stated
    category: str = "other"
    quote: str  # exact words from the transcript
    source_url: str
    page: int
    doc_id: str
    # Later calls that repeated this same commitment. They don't count again in the score.
    reiterations: list[Reiteration] = []
    created_at: datetime = Field(default_factory=utcnow)


class Verdict(BaseModel):
    promise_id: str
    company: str
    status: Status
    actual: str | None = None  # e.g. "17.8%"
    evidence_quote: str | None = None
    evidence_url: str | None = None
    evidence_page: int | None = None
    evidence_doc_ids: list[str] = []
    reasoning: str
    confidence: float | None = None
    model: str | None = None
    checked_at: datetime = Field(default_factory=utcnow)


class TrendPoint(BaseModel):
    quarter: str
    score: float
    resolved: int


class CompanyScore(BaseModel):
    company: str
    score: float | None  # 0-100; None until at least one promise is resolved
    kept: int = 0
    partially_kept: int = 0
    missed: int = 0
    pending: int = 0
    trend: list[TrendPoint] = []
    updated_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- LLM outputs


Category = Literal[
    "revenue", "margin", "profit", "capex", "capacity", "debt", "volume",
    "market_share", "product", "expansion", "cost", "dividend", "other",
]  # fmt: skip


class ExtractedPromise(BaseModel):
    speaker: str = Field(
        description="Role or name of the person, e.g. 'CFO' or 'Rajesh Kumar, CEO'"
    )
    metric: str = Field(description="What is promised, e.g. 'EBITDA margin', 'new plant'")
    target: str = Field(
        description="The measurable target, e.g. '20%', 'commissioned', 'Rs 500 cr'"
    )
    deadline: str = Field(
        description="Absolute deadline like 'Q3 FY26' or 'FY27', resolved against the call's "
        "quarter. Use 'unspecified' if none was given."
    )
    quote: str = Field(description="The promise copied word for word from the transcript")
    page: int = Field(description="Page number from the [Page N] marker where the quote appears")
    category: Category = "other"
    reiterates: str | None = Field(
        None,
        description="Id of the open promise from an earlier call that this repeats with the "
        "same target and deadline; null if it is new or the target/deadline changed",
    )


class ExtractionResult(BaseModel):
    promises: list[ExtractedPromise]


class VerificationResult(BaseModel):
    status: Literal["kept", "missed", "partially_kept", "insufficient_evidence"]
    actual: str | None = Field(None, description="What was actually delivered, e.g. '17.8%'")
    evidence_quote: str | None = Field(
        None, description="Exact words from one evidence document that support the verdict"
    )
    evidence_doc: int | None = Field(None, description="Number N of the [Document N] quoted")
    evidence_page: int | None = Field(None, description="Page number of the evidence quote")
    reasoning: str = Field(description="One or two sentences comparing the target to the actual")
    confidence: float = Field(ge=0, le=1)


class AskResult(BaseModel):
    answer: str
    cited_promise_ids: list[str] = []
