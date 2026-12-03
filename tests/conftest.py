from collections.abc import Callable

import mongomock
import pytest

from core.config import Settings
from core.db import Store
from core.llm import LLMResponse
from core.schemas import Company, Document


class FakeLLM:
    """Stands in for Gemini. ``responses`` maps a task to a model instance or a function
    ``(prompt, tier) -> model instance``."""

    def __init__(self, responses: dict[str, object | Callable]):
        self.responses = responses
        self.calls: list[dict] = []

    def structured(self, *, task, system, prompt, schema, pdfs=(), tier=None, doc_id=None):
        self.calls.append({"task": task, "tier": tier, "prompt": prompt})
        r = self.responses[task]
        data = r(prompt, tier) if callable(r) else r
        assert isinstance(data, schema)
        return LLMResponse(data, f"fake-{tier or 'routed'}", cached=False)


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal text PDF with one page per string (lines split on newlines)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    page_ids = [4 + 2 * i for i in range(len(pages))]
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in page_ids)}] "
        f"/Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for pid, text in zip(page_ids, pages, strict=True):
        body = " ".join(f"({esc(line)}) Tj T*" for line in text.split("\n"))
        stream = f"BT /F1 11 Tf 50 750 Td 14 TL {body} ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {pid + 1} 0 R >>".encode()
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream".encode())

    out, offsets = b"%PDF-1.4\n", []
    for n, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


TRANSCRIPT_PAGES = [
    "Moderator: Good evening and welcome to the ABC Industries Q1 FY26 earnings call.\n"
    "Analyst: What is the margin outlook for the year?",
    "Ravi Menon, CFO: We expect EBITDA margins to reach 20% by Q3 of this fiscal year,\n"
    "helped by lower input costs. We will also be net-debt-free by March 2026.",
    "Asha Rao, CEO: The new Pune plant will be commissioned in the third quarter, adding\n"
    "40,000 tonnes of capacity. Thank you all for joining.",
]

RESULTS_PAGES = [
    "ABC Industries Limited - Statement of unaudited results for the quarter ended\n"
    "31 December 2025. EBITDA margin for the quarter stood at 17.8% compared with 16.1%.",
]


@pytest.fixture
def store() -> Store:
    return Store(mongomock.MongoClient(tz_aware=True)["saydo_test"])


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-key",
        pdf_cache_dir=tmp_path / "pdfs",
        http_min_interval_s=0,
        llm_min_interval_s=0,
        llm_max_retries=1,
        min_chars_per_page=10,
    )


@pytest.fixture
def company() -> Company:
    return Company(symbol="ABC", name="ABC Industries", sector="Materials")


def make_doc(kind: str, quarter: str, pages: list[str], doc_id: str | None = None) -> Document:
    return Document(
        id=doc_id or f"{kind}-{quarter}".replace(" ", ""),
        company="ABC",
        kind=kind,
        quarter=quarter,
        title=f"ABC {kind} {quarter}",
        source_url=f"https://example.com/abc-{kind}-{quarter.replace(' ', '')}.pdf",
        sha256="0" * 64,
        pages=pages,
    )


@pytest.fixture
def seeded(store, company) -> Store:
    store.upsert_company(company)
    store.upsert_document(make_doc("transcript", "Q1 FY26", TRANSCRIPT_PAGES))
    store.upsert_document(make_doc("results", "Q3 FY26", RESULTS_PAGES))
    return store
