"""Where filings come from.

Two sources feed the pipeline:

* ``companies.yaml``: companies to track, plus any documents listed by hand
  (a URL or a local file path). This always works and is the way to add
  filings that discovery misses.
* BSE corporate announcements: for companies with a ``bse_code``, new
  transcripts and results are discovered automatically. BSE changes its site
  from time to time; if discovery breaks, it logs a warning and the
  hand-listed documents still flow.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import yaml

from core.periods import Quarter, parse_quarter
from core.schemas import Company, DocKind
from ingest.http import DisallowedByRobots, PoliteClient

log = logging.getLogger(__name__)


@dataclass
class Candidate:
    company: str
    kind: DocKind
    url: str  # http(s) URL or local file path
    quarter: Quarter
    title: str
    filed_on: date | None = None
    alt_urls: list[str] = field(default_factory=list)  # tried if `url` returns 404


@dataclass
class CompanyConfig:
    company: Company
    documents: list[Candidate]


def load_companies(path: Path) -> list[CompanyConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    configs = []
    for entry in data.get("companies") or []:
        company = Company(
            symbol=entry["symbol"],
            name=entry.get("name", entry["symbol"]),
            sector=entry.get("sector"),
            bse_code=str(entry["bse_code"]) if entry.get("bse_code") else None,
        )
        docs = []
        for d in entry.get("documents") or []:
            quarter = parse_quarter(str(d["quarter"]))
            if quarter is None:
                raise ValueError(f"{company.symbol}: cannot parse quarter {d['quarter']!r}")
            docs.append(
                Candidate(
                    company=company.symbol,
                    kind=d["kind"],
                    url=str(d["url"]),
                    quarter=quarter,
                    title=d.get("title") or f"{company.name} {d['kind']} {quarter}",
                )
            )
        configs.append(CompanyConfig(company, docs))
    return configs


# --------------------------------------------------------------------------- BSE discovery

BSE_API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
BSE_ATTACHMENT = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/{name}"
BSE_ATTACHMENT_ARCHIVE = "https://www.bseindia.com/xml-data/corpfiling/AttachHis/{name}"
BSE_WINDOW_DAYS = 90  # BSE rejects long date ranges with 400 Bad Request
BSE_MAX_PAGES = 20

_TRANSCRIPT = re.compile(r"transcript", re.I)
_RESULTS = re.compile(r"financial results?|quarterly results?|results for the quarter", re.I)
# Filings that mention results but don't contain them: meeting notices, newspaper ads, etc.
_NOT_RESULTS = re.compile(r"intimation|newspaper|trading window|press release", re.I)
_ENDED = r"(?:quarter|period|year)\s+ended\s+(?:on\s+)?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
# 30th September, 2026
_ENDED_DMY = re.compile(_ENDED + _DAY + r"\s+([a-z]+),?\s+(\d{4})", re.I)
# September 30, 2026
_ENDED_MDY = re.compile(_ENDED + r"([a-z]+)\s+" + _DAY + r",?\s+(\d{4})", re.I)
_MONTH = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
)}  # fmt: skip


def _classify(text: str) -> DocKind | None:
    if _TRANSCRIPT.search(text):
        return "transcript"
    if _RESULTS.search(text) and not _NOT_RESULTS.search(text):
        return "results"
    return None


def _period_end(text: str) -> date | None:
    for pattern, (d, m, y) in ((_ENDED_DMY, (1, 2, 3)), (_ENDED_MDY, (2, 1, 3))):
        if match := pattern.search(text):
            month = _MONTH.get(match[m][:3].lower())
            if month:
                try:
                    return date(int(match[y]), month, int(match[d]))
                except ValueError:
                    continue
    return None


def _quarter_from_text(text: str, filed: date) -> Quarter:
    """The quarter a filing covers: from its headline if plausible, else from its date."""
    end = _period_end(text)
    quarter = Quarter.containing(end) if end else parse_quarter(text)
    latest = Quarter.containing(filed)
    # A filing cannot cover a future quarter, and rarely one more than two years old.
    if quarter is None or not latest.shift(-8) <= quarter <= latest:
        return Quarter.reported_on(filed)
    return quarter


def discover_bse(client: PoliteClient, company: Company, since: date) -> list[Candidate]:
    if not company.bse_code:
        return []
    found: list[Candidate] = []
    start, today = since, date.today()
    try:
        while start <= today:
            end = min(start + timedelta(days=BSE_WINDOW_DAYS - 1), today)
            found += _discover_window(client, company, start, end)
            start = end + timedelta(days=1)
    except DisallowedByRobots:
        log.warning("BSE announcements are disallowed by robots.txt; skipping discovery")
    return _latest_per_quarter(found)


def _discover_window(client: PoliteClient, company: Company, start: date, end: date):
    params = {
        "pageno": 1,
        "strCat": "-1",
        "strPrevDate": start.strftime("%Y%m%d"),
        "strScrip": company.bse_code,
        "strSearch": "P",
        "strToDate": end.strftime("%Y%m%d"),
        "strType": "C",
        "subcategory": "-1",
    }
    found: list[Candidate] = []
    try:
        while params["pageno"] <= BSE_MAX_PAGES:
            resp = client.get(
                BSE_API, params=params, headers={"Referer": "https://www.bseindia.com/"}
            )
            rows = resp.json().get("Table") or []
            if not rows:
                break
            for row in rows:
                if candidate := _candidate_from_row(company, row):
                    found.append(candidate)
            params["pageno"] += 1
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        log.warning("BSE discovery failed for %s (%s to %s): %s", company.symbol, start, end, exc)
    return found


def _candidate_from_row(company: Company, row: dict) -> Candidate | None:
    text = " ".join(str(row.get(k) or "") for k in ("NEWSSUB", "HEADLINE", "SUBCATNAME"))
    kind = _classify(text)
    attachment = str(row.get("ATTACHMENTNAME") or "")
    if not kind or not attachment.lower().endswith(".pdf"):
        return None
    filed = datetime.fromisoformat(str(row["NEWS_DT"])[:19]).date()
    return Candidate(
        company=company.symbol,
        kind=kind,
        url=BSE_ATTACHMENT.format(name=attachment),
        alt_urls=[BSE_ATTACHMENT_ARCHIVE.format(name=attachment)],
        quarter=_quarter_from_text(text, filed),
        title=str(row.get("NEWSSUB") or row.get("HEADLINE") or "")[:300],
        filed_on=filed,
    )


def _latest_per_quarter(candidates: list[Candidate]) -> list[Candidate]:
    """Keep one document per (kind, quarter): the latest filing, which supersedes corrections."""
    best: dict[tuple[str, Quarter], Candidate] = {}
    for c in candidates:
        key = (c.kind, c.quarter)
        if key not in best or (c.filed_on or date.min) > (best[key].filed_on or date.min):
            best[key] = c
    return list(best.values())


def default_since(lookback_days: int) -> date:
    return date.today() - timedelta(days=lookback_days)
