from agents.scoring import credibility, score_company
from core.schemas import Promise, Verdict


def _promise(pid: str, due: str) -> Promise:
    return Promise(
        id=pid, company="ABC", quarter_made="Q1 FY26", speaker="CFO", metric="m", target="t",
        deadline=due, deadline_quarter=due, quote="q", source_url="u", page=1, doc_id="d",
    )  # fmt: skip


def _verdict(pid: str, status: str) -> Verdict:
    return Verdict(promise_id=pid, company="ABC", status=status, reasoning="r")


def test_credibility_formula():
    assert credibility(0, 0) is None
    assert credibility(1, 1) == 66.7  # one kept promise is not a perfect record
    assert credibility(0, 1) == 33.3
    assert credibility(10, 10) == 91.7


def test_score_company_counts_and_trend():
    promises = [
        _promise("a", "Q2 FY26"),
        _promise("b", "Q2 FY26"),
        _promise("c", "Q3 FY26"),
        _promise("d", "Q4 FY26"),  # no verdict yet: pending
    ]
    verdicts = {
        "a": _verdict("a", "kept"),
        "b": _verdict("b", "partially_kept"),
        "c": _verdict("c", "missed"),
    }
    score = score_company("ABC", promises, verdicts)

    assert (score.kept, score.partially_kept, score.missed, score.pending) == (1, 1, 1, 1)
    assert score.score == credibility(1.5, 3)
    assert [t.quarter for t in score.trend] == ["Q2 FY26", "Q3 FY26"]
    assert score.trend[0].score == credibility(1.5, 2)
    assert score.trend[-1].resolved == 3


def test_no_resolved_promises_means_no_score():
    score = score_company("ABC", [_promise("a", "Q4 FY26")], {})
    assert score.score is None and score.pending == 1 and score.trend == []
