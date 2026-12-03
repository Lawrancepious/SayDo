"""Fetch new filings, extract their text and store them as Documents."""

import hashlib
import logging
from datetime import date, timedelta
from pathlib import Path

import httpx

from core.config import Settings, get_settings
from core.db import Store
from core.pdf import extract_pages, looks_scanned
from core.schemas import Document, make_id
from ingest.http import PoliteClient
from ingest.sources import Candidate, CompanyConfig, default_since, discover_bse

log = logging.getLogger(__name__)


def _is_remote(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def pdf_cache_path(settings: Settings, sha256: str) -> Path:
    return settings.pdf_cache_dir / f"{sha256}.pdf"


def _fetch(candidate: Candidate, client: PoliteClient) -> tuple[str, bytes]:
    """Fetch the first of the candidate's URLs that exists. Returns (url, content)."""
    if not _is_remote(candidate.url):
        return candidate.url, Path(candidate.url).read_bytes()
    urls = [candidate.url, *candidate.alt_urls]
    for url in urls[:-1]:
        try:
            return url, client.get(url).content
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
    return urls[-1], client.get(urls[-1]).content


def ingest_company(
    store: Store,
    config: CompanyConfig,
    client: PoliteClient,
    since: date | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    settings = settings or get_settings()
    store.upsert_company(config.company)
    if since is None:
        # After the first run, only look a month behind the newest filing already stored.
        known = [d.filed_on for d in store.list_documents(config.company.symbol) if d.filed_on]
        since = (
            max(known) - timedelta(days=30)
            if known
            else default_since(settings.ingest_lookback_days)
        )

    candidates = list(config.documents) + discover_bse(client, config.company, since)
    added: list[Document] = []
    for c in candidates:
        if any(store.has_document_url(u) for u in (c.url, *c.alt_urls)):
            continue
        try:
            url, data = _fetch(c, client)
        except Exception as exc:
            log.warning("could not fetch %s: %s", c.url, exc)
            continue
        if not data.startswith(b"%PDF"):
            log.warning("not a PDF, skipping: %s", c.url)
            continue

        sha = hashlib.sha256(data).hexdigest()
        cache = pdf_cache_path(settings, sha)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)

        pages = extract_pages(data)
        doc = Document(
            id=make_id(c.company, c.kind, str(c.quarter), sha),
            company=c.company,
            kind=c.kind,
            quarter=str(c.quarter),
            title=c.title,
            source_url=url,
            filed_on=c.filed_on,
            sha256=sha,
            pages=pages,
            needs_pdf=looks_scanned(pages, settings.min_chars_per_page),
        )
        store.upsert_document(doc)
        added.append(doc)
        log.info("stored %s %s %s (%d pages)", c.company, c.kind, c.quarter, len(pages))
    return added
