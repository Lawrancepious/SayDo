import json
from datetime import date, datetime, timedelta

import httpx

from core.periods import Quarter
from core.schemas import Company
from eval.matching import PRF, match
from eval.run import evaluate, load_labels
from ingest.http import PoliteClient
from ingest.pipeline import _fetch, ingest_company
from ingest.sources import (
    BSE_WINDOW_DAYS,
    Candidate,
    _candidate_from_row,
    _classify,
    _quarter_from_text,
    discover_bse,
    load_companies,
)
from tests.conftest import TRANSCRIPT_PAGES, make_pdf
from tests.test_pipeline import fake_llm


def test_ingest_local_pdf(tmp_path, store, settings):
    pdf = tmp_path / "abc_q1fy26.pdf"
    pdf.write_bytes(make_pdf(TRANSCRIPT_PAGES))
    manifest = tmp_path / "companies.yaml"
    manifest.write_text(
        f"""
companies:
  - symbol: ABC
    name: ABC Industries
    documents:
      - kind: transcript
        quarter: Q1 FY26
        url: {pdf.as_posix()}
""",
        encoding="utf-8",
    )
    [config] = load_companies(manifest)
    with PoliteClient(settings) as client:
        added = ingest_company(store, config, client, settings=settings)
        assert len(added) == 1
        assert ingest_company(store, config, client, settings=settings) == []  # already stored

    doc = added[0]
    assert (doc.kind, doc.quarter, len(doc.pages)) == ("transcript", "Q1 FY26", 3)
    assert "EBITDA margins to reach 20%" in doc.pages[1]
    assert not doc.needs_pdf
    assert (settings.pdf_cache_dir / f"{doc.sha256}.pdf").exists()
    assert store.get_company("ABC").name == "ABC Industries"


def test_bse_headline_parsing():
    assert _classify("Transcript of Earnings Call for Q2 FY26") == "transcript"
    assert _classify("Financial Results for the quarter ended September 30, 2025") == "results"
    assert _classify("Board Meeting Intimation") is None
    # Real TCS notice that displaced the actual results before this check existed.
    notice = "Board Meeting Intimation for Approval Of Financial Results And Consideration Of"
    assert _classify(notice) is None
    filed = date(2025, 11, 10)
    assert (
        str(_quarter_from_text("results for the quarter ended 30th September, 2025", filed))
        == "Q2 FY26"
    )
    assert str(_quarter_from_text("Earnings call transcript", filed)) == "Q2 FY26"


def test_real_tcs_headline_parses_to_the_right_quarter():
    # Was stored as "Q2 FY31": "September 30" was read as September 2030.
    headline = (
        "Financial Results For The Quarter And Six-Month Period Ended September 30, 2026 "
        "And Declaration Of Second Interim Dividend"
    )
    assert str(_quarter_from_text(headline, date(2026, 10, 8))) == "Q2 FY27"


def test_implausible_headline_quarter_falls_back_to_filing_date():
    assert str(_quarter_from_text("Outlook for FY31", date(2026, 10, 8))) == "Q2 FY27"


class _StubClient:
    def __init__(self, responses=None):
        self.responses = responses or {}
        self.requests: list[tuple[str, dict]] = []

    def get(self, url, params=None, **kwargs):
        self.requests.append((url, dict(params or {})))
        outcome = self.responses.get(url, {"Table": []})
        request = httpx.Request("GET", url)
        if isinstance(outcome, int):
            response = httpx.Response(outcome, request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)
        return (
            httpx.Response(200, json=outcome, request=request)
            if isinstance(outcome, dict)
            else httpx.Response(200, content=outcome, request=request)
        )


def test_bse_discovery_uses_short_date_windows():
    client = _StubClient()
    company = Company(symbol="TCS", name="TCS", bse_code="532540")
    discover_bse(client, company, date.today() - timedelta(days=730))
    windows = [(p["strPrevDate"], p["strToDate"]) for _, p in client.requests]
    assert len(windows) == 9  # 731 days in 90-day windows
    for start, end in windows:
        span = datetime.strptime(end, "%Y%m%d") - datetime.strptime(start, "%Y%m%d")
        assert span.days < BSE_WINDOW_DAYS


def test_bse_row_becomes_candidate_with_archive_fallback():
    row = {
        "NEWSSUB": "Financial Results For The Quarter Ended September 30, 2026",
        "ATTACHMENTNAME": "abc.pdf",
        "NEWS_DT": "2026-10-08T17:30:00",
    }
    c = _candidate_from_row(Company(symbol="TCS", name="TCS", bse_code="1"), row)
    assert (c.kind, str(c.quarter), c.filed_on) == ("results", "Q2 FY27", date(2026, 10, 8))
    assert c.url.endswith("/AttachLive/abc.pdf") and c.alt_urls[0].endswith("/AttachHis/abc.pdf")


def test_fetch_falls_back_to_archive_on_404():
    live, archive = "https://x.test/AttachLive/a.pdf", "https://x.test/AttachHis/a.pdf"
    client = _StubClient({live: 404, archive: b"%PDF-1.4 data"})
    c = Candidate("TCS", "results", live, Quarter(2027, 2), "t", alt_urls=[archive])
    assert _fetch(c, client) == (archive, b"%PDF-1.4 data")


def test_matching_and_prf():
    gold = ["We expect margins to reach 20% by Q3", "Plant will be commissioned in Q3"]
    pred = [
        "the new plant will be commissioned in Q3",
        "Revenue will double",
        "margins to reach 20% by Q3",
    ]
    assert sorted(match(gold, pred)) == [(0, 2), (1, 0)]
    prf = PRF()
    prf.add(tp=2, n_pred=3, n_gold=2)
    assert round(prf.precision, 2) == 0.67 and prf.recall == 1.0 and round(prf.f1, 2) == 0.8


def test_evaluate_end_to_end(tmp_path, seeded):
    from agents.graph import run_company

    run_company(seeded, fake_llm(), "ABC")
    (tmp_path / "ABC_Q1FY26.json").write_text(json.dumps({
        "company": "ABC", "quarter": "Q1 FY26",
        "promises": [
            {"quote": "We expect EBITDA margins to reach 20% by Q3 of this fiscal year",
             "verdict": "missed"},
            {"quote": "The new Pune plant will be commissioned in the third quarter"},
        ],
    }))  # fmt: skip
    (tmp_path / "_template.json").write_text("{}")
    labels = load_labels(tmp_path)
    assert len(labels) == 1

    metrics, notes = evaluate(seeded, labels)
    assert metrics["Promise extraction F1 (vs. hand labels)"].startswith("0.50")
    assert metrics["Verifier accuracy (vs. manual review)"].startswith("100.0%")
    assert metrics["Grounded quotes"].startswith("66.7%")
    assert notes == []


def test_evaluate_counts_repeats_in_the_later_transcript(tmp_path, seeded):
    from agents.graph import run_company
    from tests.conftest import FakeLLM, make_doc
    from tests.test_pipeline import MISSED, Q2_PAGES, _extract_with_repeats

    seeded.upsert_document(make_doc("transcript", "Q2 FY26", Q2_PAGES))
    run_company(seeded, FakeLLM({"extract": _extract_with_repeats, "verify": MISSED}), "ABC")
    (tmp_path / "ABC_Q2FY26.json").write_text(json.dumps({
        "company": "ABC", "quarter": "Q2 FY26",
        "promises": [
            {"quote": "we expect EBITDA margins to reach 20% by Q3 of this fiscal year",
             "verdict": "missed"},
            {"quote": "we now see net debt being cut to Rs 200 crore by FY27"},
        ],
    }))  # fmt: skip
    metrics, _ = evaluate(seeded, load_labels(tmp_path))
    assert metrics["Promise extraction F1 (vs. hand labels)"].startswith("1.00")
    assert metrics["Verifier accuracy (vs. manual review)"].startswith("100.0%")
