"""Verifier agent: once a promise falls due, read later filings and decide what happened."""

import logging
from collections import defaultdict

from agents.grounding import ground_quote
from agents.prompts import EVIDENCE_DOC, VERIFY_PROMPT, VERIFY_SYSTEM
from core.db import Store
from core.llm import LLM, LLMError
from core.pdf import with_page_markers
from core.periods import Quarter, parse_quarter
from core.schemas import RESOLVED, Company, Document, Promise, Verdict, VerificationResult

log = logging.getLogger(__name__)

# Flash-Lite answers first; below this confidence the question goes to Flash.
ESCALATE_BELOW = 0.7
# Evidence comes from the deadline quarter and, if already filed, the one after it.
EVIDENCE_QUARTERS = 2


def evidence_for(promise: Promise, docs: list[Document]) -> list[Document]:
    due = parse_quarter(promise.deadline_quarter)
    by_quarter: dict[Quarter, list[Document]] = defaultdict(list)
    for d in docs:
        q = parse_quarter(d.quarter)
        if q is not None and due is not None and q >= due:
            by_quarter[q].append(d)
    chosen = sorted(by_quarter)[:EVIDENCE_QUARTERS]
    # Results first: they hold the reported figures.
    return [d for q in chosen for d in sorted(by_quarter[q], key=lambda d: d.kind != "results")]


def _prompt(promise: Promise, company: Company, evidence: list[Document]) -> str:
    documents = "\n".join(
        EVIDENCE_DOC.format(
            n=n,
            kind="Quarterly results" if d.kind == "results" else "Earnings-call transcript",
            quarter=d.quarter,
            title=d.title,
            text=with_page_markers(d.pages),
        )
        for n, d in enumerate(evidence, start=1)
    )
    return VERIFY_PROMPT.format(
        name=company.name, symbol=company.symbol, documents=documents,
        **promise.model_dump(include={"quarter_made", "speaker", "metric", "target",
                                      "deadline_quarter", "deadline", "quote"}),
    )  # fmt: skip


def verify_promise(
    llm: LLM, promise: Promise, company: Company, evidence: list[Document]
) -> Verdict:
    prompt = _prompt(promise, company, evidence)
    call = dict(task="verify", system=VERIFY_SYSTEM, prompt=prompt, schema=VerificationResult)
    resp = llm.structured(**call)
    if resp.data.confidence < ESCALATE_BELOW:
        resp = llm.structured(**call, tier="flash")
    r = resp.data

    status = "pending" if r.status == "insufficient_evidence" else r.status
    reasoning = r.reasoning
    doc = (
        evidence[r.evidence_doc - 1]
        if r.evidence_doc and 0 < r.evidence_doc <= len(evidence)
        else None
    )
    page = r.evidence_page

    if status in RESOLVED:
        grounding = (
            ground_quote(r.evidence_quote, doc.pages, r.evidence_page)
            if doc and r.evidence_quote
            else None
        )
        if not grounding or not grounding.found:
            status = "pending"
            reasoning = (
                f"Held for review: the evidence quote was not found in the source. {reasoning}"
            )
        else:
            page = grounding.page

    return Verdict(
        promise_id=promise.id,
        company=promise.company,
        status=status,
        actual=r.actual,
        evidence_quote=r.evidence_quote,
        evidence_url=doc.source_url if doc else None,
        evidence_page=page,
        evidence_doc_ids=[d.id for d in evidence],
        reasoning=reasoning,
        confidence=r.confidence,
        model=resp.model,
    )


def verify_company(store: Store, llm: LLM, company: Company) -> tuple[int, list[str]]:
    """Verify every due promise that has new evidence. Returns (verdicts written, errors)."""
    docs = store.list_documents(company.symbol)
    existing = store.verdicts_by_promise(company.symbol)
    written, errors = 0, []
    for promise in store.list_promises(company.symbol):
        previous = existing.get(promise.id)
        if previous and previous.status in RESOLVED:
            continue  # verdicts are final once resolved
        evidence = evidence_for(promise, docs)
        if not evidence:
            continue  # deadline results not filed yet
        if previous and set(previous.evidence_doc_ids) == {d.id for d in evidence}:
            continue  # already checked against exactly this evidence
        try:
            store.save_verdict(verify_promise(llm, promise, company, evidence))
            written += 1
        except LLMError as exc:
            log.error("verify %s failed: %s", promise.id, exc)
            errors.append(f"verify {promise.id}: {exc}")
    return written, errors
