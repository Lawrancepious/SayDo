"""Promise Extractor agent: reads a whole transcript and returns candidate promises."""

import re

from agents.prompts import EXTRACT_PROMPT, EXTRACT_SYSTEM
from core.llm import LLM
from core.pdf import with_page_markers
from core.periods import Quarter, parse_quarter
from core.schemas import (
    Company,
    Document,
    ExtractedPromise,
    ExtractionResult,
    Promise,
    Reiteration,
    make_id,
)

# With no stated deadline, a promise is checked a year after it was made.
DEFAULT_HORIZON_QUARTERS = 4


def _open_promise_lines(promises: list[Promise]) -> str:
    if not promises:
        return "(none)"
    return "\n".join(
        f"- {p.id} | {p.quarter_made} | {p.speaker} | {p.metric} -> {p.target} | "
        f"{p.deadline_quarter}"
        for p in promises
    )


def extract_candidates(
    llm: LLM, doc: Document, company: Company, open_promises: list[Promise] = ()
) -> list[ExtractedPromise]:
    prompt = EXTRACT_PROMPT.format(
        name=company.name,
        symbol=company.symbol,
        quarter=doc.quarter,
        title=doc.title,
        open_promises=_open_promise_lines(list(open_promises)),
        text=with_page_markers(doc.pages),
    )
    resp = llm.structured(
        task="extract",
        system=EXTRACT_SYSTEM,
        prompt=prompt,
        schema=ExtractionResult,
        doc_id=doc.id,
    )
    return resp.data.promises


def resolve_deadline(stated: str, made: Quarter) -> tuple[Quarter, bool]:
    """Return (deadline quarter, inferred?). A deadline is always after the call's quarter."""
    parsed = parse_quarter(stated)
    if parsed is None:
        return made.shift(DEFAULT_HORIZON_QUARTERS), True
    return max(parsed, made.next()), False


def to_promise(candidate: ExtractedPromise, doc: Document, page: int) -> Promise:
    made = parse_quarter(doc.quarter)
    assert made is not None, f"document {doc.id} has an invalid quarter {doc.quarter!r}"
    deadline, inferred = resolve_deadline(candidate.deadline, made)
    return Promise(
        id=make_id(doc.company, doc.quarter, " ".join(candidate.quote.lower().split())),
        company=doc.company,
        quarter_made=doc.quarter,
        speaker=candidate.speaker,
        metric=candidate.metric,
        target=candidate.target,
        deadline=candidate.deadline,
        deadline_quarter=str(deadline),
        deadline_inferred=inferred,
        category=candidate.category,
        quote=candidate.quote,
        source_url=doc.source_url,
        page=page,
        doc_id=doc.id,
    )


def _key(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+|\d+(?:\.\d+)?|%", text.lower()))


def find_repeat(promise: Promise, open_promises: list[Promise]) -> str | None:
    """Backup for the model's ``reiterates``: same metric, target and deadline is a repeat."""
    key = (_key(promise.metric), _key(promise.target), promise.deadline_quarter)
    for p in open_promises:
        if (_key(p.metric), _key(p.target), p.deadline_quarter) == key:
            return p.id
    return None


def to_reiteration(candidate: ExtractedPromise, doc: Document, page: int) -> Reiteration:
    return Reiteration(
        quarter=doc.quarter,
        speaker=candidate.speaker,
        quote=candidate.quote,
        page=page,
        doc_id=doc.id,
        source_url=doc.source_url,
    )
