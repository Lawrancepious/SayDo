"""Grounding check: is a quote really in the source document, word for word?

PDF text extraction mangles text in predictable ways, so the check runs in two passes:

1. Words: both sides are reduced to lowercase alphanumeric words, which absorbs
   whitespace, line-break hyphens, punctuation and typographic quotes. The words and
   their order must match exactly.
2. Characters: some PDFs print "ff", "fi", "fl" as single ligature glyphs that the text
   extractor drops ("efforts" comes out as "e orts"), and some lose the hyphen in
   ranges ("38-39" becomes "3839"). As a fallback, both sides are compared with spaces
   and those letter pairs removed. Every other letter and digit must still match, so a
   changed figure or word is still rejected.
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")
_ELLIPSIS = re.compile(r"\.\.\.|…")
# Extractors drop either the whole ligature ("ffi") or only part of it ("ff" of "ffi").
_LIGATURES = (re.compile(r"ff"), re.compile(r"ff[il]|f[il]|ff"))
MIN_WORDS = 4


def words(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    return " ".join(_WORD.findall(text))


@dataclass
class Grounding:
    found: bool
    page: int | None = None  # 1-based page where the quote starts


def _in_order(haystack: str, segments: list[str], sep: str) -> bool:
    """All segments appear in ``haystack`` in order (on word boundaries when ``sep`` is a space)."""
    hay, pos = f"{sep}{haystack}{sep}", 0
    for seg in segments:
        idx = hay.find(f"{sep}{seg}{sep}", pos)
        if idx < 0:
            return False
        pos = idx + len(seg) + len(sep)
    return True


def _search(
    pages: list[str], segments: list[str], order: list[int], norm: Callable[[str], str], sep: str
) -> int | None:
    segs = [norm(s) for s in segments]
    normed = [norm(p) for p in pages]
    for i in order:
        if _in_order(normed[i], segs, sep):
            return i + 1
    for i in range(len(pages) - 1):  # quotes can run across a page break
        if _in_order(f"{normed[i]}{sep}{normed[i + 1]}", segs, sep):
            return i + 1
    return None


def ground_quote(quote: str, pages: list[str], hint_page: int | None = None) -> Grounding:
    # A model told not to use ellipses sometimes still does; accept the parts in order.
    segments = [part for part in _ELLIPSIS.split(quote) if words(part)]
    if sum(len(words(s).split()) for s in segments) < MIN_WORDS:
        return Grounding(False)

    order = list(range(len(pages)))
    if hint_page and 1 <= hint_page <= len(pages):
        order.remove(hint_page - 1)
        order.insert(0, hint_page - 1)

    if (page := _search(pages, segments, order, words, " ")) is not None:
        return Grounding(True, page)
    for ligature in _LIGATURES:

        def compact(text: str, lig=ligature) -> str:
            return lig.sub("", words(text).replace(" ", ""))

        if (page := _search(pages, segments, order, compact, "")) is not None:
            return Grounding(True, page)
    return Grounding(False)
