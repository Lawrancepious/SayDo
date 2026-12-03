"""PDF text extraction and the page-marked text format the agents read."""

import io
import logging

from pypdf import PdfReader

log = logging.getLogger(__name__)


def extract_pages(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # pypdf can fail on individual malformed pages
            log.warning("could not read page %d: %s", i, exc)
            pages.append("")
    return pages


def looks_scanned(pages: list[str], min_chars_per_page: int) -> bool:
    if not pages:
        return True
    return sum(len(p.strip()) for p in pages) / len(pages) < min_chars_per_page


def with_page_markers(pages: list[str]) -> str:
    """Join pages as ``[Page N]`` blocks so the LLM can cite page numbers."""
    return "\n\n".join(f"[Page {i}]\n{text.strip()}" for i, text in enumerate(pages, start=1))
