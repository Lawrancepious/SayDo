"""Indian fiscal quarters.

Indian companies report on an April-March fiscal year: FY26 runs from 1 April 2025
to 31 March 2026, so Q1 FY26 = Apr-Jun 2025 and Q4 FY26 = Jan-Mar 2026.
"""

import re
from dataclasses import dataclass
from datetime import date

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}


@dataclass(frozen=True, order=True)
class Quarter:
    fy: int  # full fiscal year in which the quarter falls, e.g. 2026 for FY26
    q: int  # 1..4

    def __post_init__(self) -> None:
        if not 1 <= self.q <= 4:
            raise ValueError(f"quarter must be 1-4, got {self.q}")

    def __str__(self) -> str:
        return f"Q{self.q} FY{self.fy % 100:02d}"

    @property
    def end_date(self) -> date:
        if self.q == 4:
            return date(self.fy, 3, 31)
        month, day = {1: (6, 30), 2: (9, 30), 3: (12, 31)}[self.q]
        return date(self.fy - 1, month, day)

    def shift(self, n: int) -> "Quarter":
        idx = self.fy * 4 + (self.q - 1) + n
        return Quarter(idx // 4, idx % 4 + 1)

    def next(self) -> "Quarter":
        return self.shift(1)

    def prev(self) -> "Quarter":
        return self.shift(-1)

    @classmethod
    def containing(cls, d: date) -> "Quarter":
        """The fiscal quarter that contains date ``d``."""
        if d.month >= 4:
            return cls(d.year + 1, (d.month - 4) // 3 + 1)
        return cls(d.year, 4)

    @classmethod
    def reported_on(cls, filed: date) -> "Quarter":
        """The quarter a filing made on ``filed`` most likely covers: the last one to end."""
        return cls.containing(filed).prev()


def _full_year(text: str) -> int:
    year = int(text)
    return year + 2000 if year < 100 else year


_Q_FY = re.compile(r"\bQ\s*([1-4])\s*[- ]?\s*FY\s*'?(\d{2,4})(?:\s*[-/]\s*(\d{2,4}))?\b", re.I)
_NQ_FY = re.compile(r"\b([1-4])\s*Q\s*FY\s*'?(\d{2,4})\b", re.I)
_H_FY = re.compile(r"\bH\s*([12])\s*[- ]?\s*FY\s*'?(\d{2,4})(?:\s*[-/]\s*(\d{2,4}))?\b", re.I)
_FY = re.compile(r"\bFY\s*'?(\d{2,4})(?:\s*[-/]\s*(\d{2,4}))?\b", re.I)
# "March 2026", "Sept '25", "September 30, 2026". A bare two-digit number after a month is
# a day, not a year, so a short year needs its apostrophe.
_MONTH_YEAR = re.compile(
    r"\b([a-z]{3,9})\.?\s*(?:\d{1,2}(?:st|nd|rd|th)?\s*,?\s*)?,?\s*(\d{4}|'\d{2})\b", re.I
)


def _fy_from_groups(first: str, second: str | None) -> int:
    # "FY 2025-26" names the year it ends in; "FY26" / "FY2026" already do.
    return _full_year(second) if second else _full_year(first)


def parse_quarter(text: str | None) -> Quarter | None:
    """Parse a period such as "Q3 FY26", "3QFY26", "H2 FY26", "FY2025-26" or "March 2026".

    Half-years and full years resolve to their last quarter (the deadline).
    Returns None when the text holds no recognisable absolute period.
    """
    if not text:
        return None
    if m := _Q_FY.search(text):
        return Quarter(_fy_from_groups(m[2], m[3]), int(m[1]))
    if m := _NQ_FY.search(text):
        return Quarter(_full_year(m[2]), int(m[1]))
    if m := _H_FY.search(text):
        return Quarter(_fy_from_groups(m[2], m[3]), 2 if m[1] == "1" else 4)
    if m := _FY.search(text):
        return Quarter(_fy_from_groups(m[1], m[2]), 4)
    for m in _MONTH_YEAR.finditer(text):
        month = _MONTHS.get(m[1].lower())
        if month:
            return Quarter.containing(date(_full_year(m[2].lstrip("'")), month, 1))
    return None
