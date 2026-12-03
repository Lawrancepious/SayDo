from datetime import date

import pytest

from core.periods import Quarter, parse_quarter


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Q3 FY26", Quarter(2026, 3)),
        ("q3fy26", Quarter(2026, 3)),
        ("Q1 FY2027", Quarter(2027, 1)),
        ("3QFY26", Quarter(2026, 3)),
        ("Q2 FY 2025-26", Quarter(2026, 2)),
        ("H1 FY26", Quarter(2026, 2)),
        ("H2 FY26", Quarter(2026, 4)),
        ("FY27", Quarter(2027, 4)),
        ("FY 2025-26", Quarter(2026, 4)),
        ("by March 2026", Quarter(2026, 4)),
        ("December 2025", Quarter(2026, 3)),
        ("Sept '25", Quarter(2026, 2)),
        ("September 30, 2026", Quarter(2027, 2)),
        ("September 30", None),  # a day, not the year 2030
        ("unspecified", None),
        ("next year", None),
        ("", None),
    ],
)
def test_parse_quarter(text, expected):
    assert parse_quarter(text) == expected


def test_quarter_arithmetic_and_dates():
    q = Quarter(2026, 4)
    assert str(q) == "Q4 FY26"
    assert q.next() == Quarter(2027, 1)
    assert Quarter(2026, 1).prev() == Quarter(2025, 4)
    assert Quarter(2026, 1).shift(4) == Quarter(2027, 1)
    assert Quarter(2026, 1).end_date == date(2025, 6, 30)
    assert q.end_date == date(2026, 3, 31)
    assert Quarter(2026, 2) < Quarter(2026, 3) < Quarter(2027, 1)


@pytest.mark.parametrize(
    "d, containing, reported",
    [
        (date(2025, 4, 1), Quarter(2026, 1), Quarter(2025, 4)),
        (date(2025, 10, 20), Quarter(2026, 3), Quarter(2026, 2)),
        (date(2026, 2, 5), Quarter(2026, 4), Quarter(2026, 3)),
    ],
)
def test_quarter_from_dates(d, containing, reported):
    assert Quarter.containing(d) == containing
    assert Quarter.reported_on(d) == reported
