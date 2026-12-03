"""LangGraph workflow for one company: extract -> ground -> verify -> score.

    START -> find_work -> extract -> ground --> verify -> score -> END
                 |           ^          |         ^
                 |           +- next ---+         |
                 |              transcript        |
                 +------- nothing to extract -----+

Transcripts are processed one at a time, oldest first, and each extraction sees the
promises still open from earlier calls. That lets the extractor mark a statement as a
repeat of an earlier promise, so one commitment repeated on four calls counts once.

``steps`` limits which stages run (``make extract`` runs only extraction;
``make verify`` only verification). Scoring is cheap and always runs.
"""

import logging
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.extractor import extract_candidates, find_repeat, to_promise, to_reiteration
from agents.grounding import ground_quote
from agents.scoring import score_company
from agents.verifier import verify_company
from core.db import Store
from core.llm import LLM, LLMError
from core.schemas import ExtractedPromise

log = logging.getLogger(__name__)

ALL_STEPS = ("extract", "verify")


class PipelineState(TypedDict, total=False):
    company: str
    steps: list[str]
    docs_to_extract: list[str]  # remaining transcripts, oldest first
    current_doc: str | None  # transcript whose candidates are waiting for grounding
    candidates: list[dict]  # ExtractedPromise dicts for current_doc
    promises_added: int
    promises_repeated: int
    promises_rejected: int
    verdicts_written: int
    score: float | None
    errors: list[str]


def build_graph(store: Store, llm: LLM):
    def find_work(state: PipelineState) -> PipelineState:
        todo = []
        for doc in store.transcripts_to_extract(state["company"]):
            if doc.needs_pdf:
                log.warning("%s has no text layer (scanned PDF); OCR is not supported", doc.title)
                store.mark_extracted(doc.id)
            else:
                todo.append(doc.id)
        return {
            "docs_to_extract": todo,
            "errors": [],
            "promises_added": 0,
            "promises_repeated": 0,
            "promises_rejected": 0,
        }

    def extract(state: PipelineState) -> PipelineState:
        doc_id, rest = state["docs_to_extract"][0], state["docs_to_extract"][1:]
        doc = store.get_document(doc_id)
        company = store.get_company(state["company"])
        open_promises = store.open_promises(company.symbol, as_of=doc.quarter)
        try:
            found = extract_candidates(llm, doc, company, open_promises)
        except LLMError as exc:  # leave the document unextracted so the next run retries
            log.error("extract %s failed: %s", doc.title, exc)
            return {
                "docs_to_extract": rest,
                "current_doc": None,
                "candidates": [],
                "errors": state["errors"] + [f"extract {doc_id}: {exc}"],
            }
        log.info("%s %s: %d candidate promises", company.symbol, doc.quarter, len(found))
        return {
            "docs_to_extract": rest,
            "current_doc": doc_id,
            "candidates": [c.model_dump() for c in found],
        }

    def ground(state: PipelineState) -> PipelineState:
        if not state.get("current_doc"):
            return {}
        doc = store.get_document(state["current_doc"])
        open_promises = store.open_promises(doc.company, as_of=doc.quarter)
        open_ids = {p.id for p in open_promises}
        added = repeated = rejected = 0
        for raw in state["candidates"]:
            candidate = ExtractedPromise(**raw)
            check = ground_quote(candidate.quote, doc.pages, candidate.page)
            if not check.found:
                rejected += 1
                store.log_rejected(doc.company, doc.id, raw, "quote not in transcript")
                continue
            promise = to_promise(candidate, doc, check.page)
            # The model's link wins; an id that isn't open is ignored. If the model didn't
            # link it, an open promise with the same metric, target and deadline still counts.
            original = (
                candidate.reiterates
                if candidate.reiterates in open_ids
                else find_repeat(promise, open_promises)
            )
            if original:
                repeated += store.add_reiteration(
                    original, to_reiteration(candidate, doc, check.page)
                )
            else:
                added += store.add_promise(promise)
        store.mark_extracted(doc.id)
        return {
            "current_doc": None,
            "promises_added": state["promises_added"] + added,
            "promises_repeated": state["promises_repeated"] + repeated,
            "promises_rejected": state["promises_rejected"] + rejected,
        }

    def verify(state: PipelineState) -> PipelineState:
        written, errors = verify_company(store, llm, store.get_company(state["company"]))
        return {"verdicts_written": written, "errors": state.get("errors", []) + errors}

    def score(state: PipelineState) -> PipelineState:
        symbol = state["company"]
        result = score_company(
            symbol, store.list_promises(symbol), store.verdicts_by_promise(symbol)
        )
        store.save_score(result)
        return {"score": result.score}

    def after_extraction(state: PipelineState) -> str:
        if state["docs_to_extract"] and "extract" in state["steps"]:
            return "extract"
        return "verify" if "verify" in state["steps"] else "score"

    graph = StateGraph(PipelineState)
    for name, fn in [("find_work", find_work), ("extract", extract), ("ground", ground),
                     ("verify", verify), ("score", score)]:  # fmt: skip
        graph.add_node(name, fn)
    graph.add_edge(START, "find_work")
    graph.add_conditional_edges("find_work", after_extraction, ["extract", "verify", "score"])
    graph.add_edge("extract", "ground")
    graph.add_conditional_edges("ground", after_extraction, ["extract", "verify", "score"])
    graph.add_edge("verify", "score")
    graph.add_edge("score", END)
    return graph.compile()


def run_company(store: Store, llm: LLM, symbol: str, steps=ALL_STEPS) -> PipelineState:
    # Two graph steps per transcript; leave plenty of headroom over LangGraph's default of 25.
    return build_graph(store, llm).invoke(
        {"company": symbol, "steps": list(steps)}, {"recursion_limit": 1000}
    )
