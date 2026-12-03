"""Credibility score: how reliably a management team delivers what it promises.

score = 100 * (points + PRIOR * 0.5) / (resolved + PRIOR)

kept = 1 point, partially kept = 0.5, missed = 0. Pending promises do not count.
The prior adds two imaginary half-kept promises, so a company with one kept promise
scores 67, not 100; the score moves towards the raw rate as the track record grows.
"""

from collections import defaultdict

from core.periods import Quarter, parse_quarter
from core.schemas import CompanyScore, Promise, TrendPoint, Verdict

POINTS = {"kept": 1.0, "partially_kept": 0.5, "missed": 0.0}
PRIOR = 2.0


def credibility(points: float, resolved: int) -> float | None:
    if resolved == 0:
        return None
    return round(100 * (points + PRIOR * 0.5) / (resolved + PRIOR), 1)


def score_company(
    company: str, promises: list[Promise], verdicts: dict[str, Verdict]
) -> CompanyScore:
    counts = dict.fromkeys(("kept", "partially_kept", "missed", "pending"), 0)
    per_quarter: dict[Quarter, list[float]] = defaultdict(list)

    for p in promises:
        v = verdicts.get(p.id)
        status = v.status if v else "pending"
        counts[status] += 1
        if status in POINTS:
            per_quarter[parse_quarter(p.deadline_quarter) or Quarter(0, 1)].append(POINTS[status])

    trend, points, resolved = [], 0.0, 0
    for quarter in sorted(per_quarter):
        points += sum(per_quarter[quarter])
        resolved += len(per_quarter[quarter])
        trend.append(
            TrendPoint(quarter=str(quarter), score=credibility(points, resolved), resolved=resolved)
        )

    return CompanyScore(company=company, score=credibility(points, resolved), trend=trend, **counts)
