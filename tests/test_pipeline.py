"""End-to-end LangGraph run with a fake LLM: extract -> ground -> verify -> score."""

import re

from agents.extractor import resolve_deadline
from agents.graph import run_company
from agents.scoring import credibility
from agents.verifier import verify_promise
from core.periods import Quarter
from core.schemas import ExtractedPromise, ExtractionResult, VerificationResult
from tests.conftest import RESULTS_PAGES, FakeLLM, make_doc

MARGIN = ExtractedPromise(
    speaker="Ravi Menon, CFO",
    metric="EBITDA margin",
    target="20%",
    deadline="Q3 FY26",
    quote="We expect EBITDA margins to reach 20% by Q3 of this fiscal year",
    page=2,
    category="margin",
)
DEBT = ExtractedPromise(
    speaker="Ravi Menon, CFO",
    metric="Net debt",
    target="zero",
    deadline="March 2026",
    quote="We will also be net-debt-free by March 2026.",
    page=1,
    category="debt",
)  # fmt: skip  (page is wrong on purpose: grounding finds the right one)
HALLUCINATED = ExtractedPromise(
    speaker="Asha Rao, CEO", metric="Exports", target="30% of revenue", deadline="FY27",
    quote="Exports will make up 30% of our revenue by FY27.", page=3,
)  # fmt: skip

MISSED = VerificationResult(
    status="missed",
    actual="17.8%",
    evidence_quote="EBITDA margin for the quarter stood at 17.8% compared with 16.1%",
    evidence_doc=1,
    evidence_page=1,
    reasoning="Margin was 17.8% in Q3 FY26 against a 20% target.",
    confidence=0.9,
)


def fake_llm(verify=MISSED) -> FakeLLM:
    return FakeLLM(
        {"extract": ExtractionResult(promises=[MARGIN, DEBT, HALLUCINATED]), "verify": verify}
    )


def test_full_pipeline(seeded):
    llm = fake_llm()
    state = run_company(seeded, llm, "ABC")

    assert state["promises_added"] == 2
    assert state["promises_rejected"] == 1  # the hallucinated quote is not in the transcript
    assert state["verdicts_written"] == 1  # only the Q3 FY26 promise has its results filed
    assert state["errors"] == []

    promises = {p.metric: p for p in seeded.list_promises("ABC")}
    assert promises["Net debt"].page == 2
    assert promises["Net debt"].deadline_quarter == "Q4 FY26"

    verdict = seeded.verdicts_by_promise("ABC")[promises["EBITDA margin"].id]
    assert verdict.status == "missed" and verdict.actual == "17.8%"
    assert verdict.evidence_url.endswith("results-Q3FY26.pdf")

    score = seeded.get_score("ABC")
    assert score.score == credibility(0, 1)
    assert (score.missed, score.pending) == (1, 1)

    # A second run has nothing new to do and makes no LLM calls.
    calls = len(llm.calls)
    state = run_company(seeded, llm, "ABC")
    assert state.get("promises_added", 0) == 0
    assert state["verdicts_written"] == 0
    assert len(llm.calls) == calls


def test_new_results_trigger_verification(seeded):
    llm = fake_llm()
    run_company(seeded, llm, "ABC")
    seeded.upsert_document(
        make_doc("results", "Q4 FY26", ["Net debt stood at zero as on 31 March 2026."])
    )

    llm.responses["verify"] = VerificationResult(
        status="kept", actual="zero", evidence_quote="Net debt stood at zero as on 31 March 2026",
        evidence_doc=1, evidence_page=1, reasoning="Net debt was zero.", confidence=0.95,
    )  # fmt: skip
    state = run_company(seeded, llm, "ABC", steps=["verify"])
    assert state["verdicts_written"] == 1
    assert seeded.get_score("ABC").kept == 1


def test_ungrounded_evidence_is_held_as_pending(seeded, company):
    bad = MISSED.model_copy(update={"evidence_quote": "EBITDA margin stood at 19.9% this quarter"})
    promise = _one_promise(seeded)
    evidence = [make_doc("results", "Q3 FY26", RESULTS_PAGES)]
    verdict = verify_promise(fake_llm(verify=bad), promise, company, evidence)
    assert verdict.status == "pending"
    assert verdict.reasoning.startswith("Held for review")


def test_low_confidence_escalates_to_flash(seeded, company):
    def verify(prompt, tier):
        return MISSED.model_copy(update={"confidence": 0.95 if tier == "flash" else 0.4})

    llm = fake_llm(verify=verify)
    promise = _one_promise(seeded)
    verdict = verify_promise(llm, promise, company, [make_doc("results", "Q3 FY26", RESULTS_PAGES)])
    assert [c["tier"] for c in llm.calls if c["task"] == "verify"] == [None, "flash"]
    assert verdict.model == "fake-flash" and verdict.confidence == 0.95


def test_extract_only_step_skips_verification(seeded):
    llm = fake_llm()
    state = run_company(seeded, llm, "ABC", steps=["extract"])
    assert state["promises_added"] == 2
    assert "verdicts_written" not in state
    assert {c["task"] for c in llm.calls} == {"extract"}


def test_resolve_deadline():
    made = Quarter(2026, 1)
    assert resolve_deadline("Q3 FY26", made) == (Quarter(2026, 3), False)
    assert resolve_deadline("unspecified", made) == (Quarter(2027, 1), True)
    assert resolve_deadline("Q1 FY26", made) == (Quarter(2026, 2), False)  # never before the call


def _one_promise(store):
    run_company(store, fake_llm(), "ABC", steps=["extract"])
    return next(p for p in store.list_promises("ABC") if p.metric == "EBITDA margin")


Q2_PAGES = [
    "Ravi Menon, CFO: Let me reiterate, we expect EBITDA margins to reach 20% by Q3 of\n"
    "this fiscal year. Separately, we now see net debt being cut to Rs 200 crore by FY27.",
]


def _extract_with_repeats(prompt, tier):
    if "Call: Q1 FY26" in prompt:
        return ExtractionResult(promises=[MARGIN, DEBT])
    # On the Q2 call the model sees Q1's open promises and links the repeat to its id.
    margin_id = re.search(r"- (\w+) \| Q1 FY26 \| [^|]+ \| EBITDA margin", prompt)[1]
    repeat = MARGIN.model_copy(
        update={
            "quote": "we expect EBITDA margins to reach 20% by Q3 of this fiscal year",
            "page": 1,
            "reiterates": margin_id,
        }
    )
    revised = ExtractedPromise(
        speaker="Ravi Menon, CFO", metric="Net debt", target="Rs 200 crore", deadline="FY27",
        quote="we now see net debt being cut to Rs 200 crore by FY27", page=1,
        reiterates="made-up-id",  # not an open promise: must be stored as a new one
    )  # fmt: skip
    return ExtractionResult(promises=[repeat, revised])


def test_repeats_on_later_calls_link_to_the_original_promise(seeded):
    seeded.upsert_document(make_doc("transcript", "Q2 FY26", Q2_PAGES))
    llm = FakeLLM({"extract": _extract_with_repeats, "verify": MISSED})

    state = run_company(seeded, llm, "ABC")

    extract_prompts = [c["prompt"] for c in llm.calls if c["task"] == "extract"]
    assert "Call: Q1 FY26" in extract_prompts[0]  # oldest transcript first
    assert "(none)" in extract_prompts[0] and "EBITDA margin" in extract_prompts[1]
    assert (state["promises_added"], state["promises_repeated"]) == (3, 1)

    promises = seeded.list_promises("ABC")
    margin = next(p for p in promises if p.metric == "EBITDA margin")
    assert [(r.quarter, r.page) for r in margin.reiterations] == [("Q2 FY26", 1)]
    assert {p.target for p in promises if p.metric == "Net debt"} == {"zero", "Rs 200 crore"}
    # The repeated promise is scored once.
    score = seeded.get_score("ABC")
    assert (score.missed, score.pending) == (1, 2)


def test_unlinked_repeat_with_same_metric_target_and_deadline_still_counts_once(seeded):
    seeded.upsert_document(make_doc("transcript", "Q2 FY26", Q2_PAGES))

    def extract(prompt, tier):
        if "Call: Q1 FY26" in prompt:
            return ExtractionResult(promises=[MARGIN, DEBT])
        # The model forgets to set ``reiterates``; the wording of the metric differs a bit.
        repeat = MARGIN.model_copy(update={
            "metric": "EBITDA Margin.", "page": 1,
            "quote": "we expect EBITDA margins to reach 20% by Q3 of this fiscal year",
        })  # fmt: skip
        return ExtractionResult(promises=[repeat])

    state = run_company(seeded, FakeLLM({"extract": extract, "verify": MISSED}), "ABC")
    assert (state["promises_added"], state["promises_repeated"]) == (2, 1)
    margin = next(p for p in seeded.list_promises("ABC") if p.metric == "EBITDA margin")
    assert [r.quarter for r in margin.reiterations] == ["Q2 FY26"]


def test_open_promises_window(seeded):
    run_company(seeded, fake_llm(), "ABC", steps=["extract"])
    assert seeded.open_promises("ABC", as_of="Q1 FY26") == []  # made on that same call
    assert len(seeded.open_promises("ABC", as_of="Q2 FY26")) == 2
    # By Q4 FY26 the margin promise (due Q3 FY26) has lapsed; the debt one (due Q4) is open.
    assert [p.metric for p in seeded.open_promises("ABC", as_of="Q4 FY26")] == ["Net debt"]
