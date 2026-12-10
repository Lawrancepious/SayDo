"""Smoke tests: every view of the Streamlit app renders against seeded data."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agents.graph import run_company
from core.db import Store
from tests.test_pipeline import fake_llm


@pytest.fixture
def app(seeded, monkeypatch):
    run_company(seeded, fake_llm(), "ABC")
    monkeypatch.setattr(Store, "from_settings", classmethod(lambda cls, settings=None: seeded))
    st.cache_data.clear()  # the app caches per process; each test has its own database
    st.cache_resource.clear()
    return AppTest.from_file("../ui/app.py", default_timeout=30)


def page_text(at) -> str:
    return " ".join(m.value for m in at.markdown)


def test_leaderboard(app):
    at = app.run()
    assert not at.exception
    text = page_text(at)
    assert "SayDo" in text and "ABC Industries" in text
    assert "Weak track record" in text  # one missed promise -> 33
    assert '<span class="sd-sr">1</span>' in text  # companies tracked


def test_view_promises_button_opens_the_company(app):
    at = app.run()
    at.button(key="open_ABC").click().run()
    assert not at.exception
    assert at.session_state["view"] == "Company"
    text = page_text(at)
    assert "sd-head-name" in text and "ABC Industries" in text
    assert "Said" in text and "Did" in text
    assert "EBITDA margins to reach 20%" in text


def test_text_from_the_database_is_escaped(app, seeded):
    seeded.db.promises.update_many({}, {"$set": {"speaker": "<script>x</script>"}})
    app.session_state["view"] = "Company"
    at = app.run()
    text = page_text(at)
    assert "<script>" not in text and "&lt;script&gt;" in text


def promise_cards(at) -> str:
    return " ".join(m.value for m in at.markdown if "sd-promise" in m.value)


def test_status_filter(app):
    app.session_state["view"] = "Company"
    at = app.run()
    assert "EBITDA margins to reach 20%" in promise_cards(at)
    at.button_group[1].set_value(["open"]).run()  # [0] is the view switcher
    assert "EBITDA margins to reach 20%" not in promise_cards(at)  # the missed one is hidden


def test_hero_shows_real_quotes_escaped(app, seeded):
    seeded.db.promises.update_many({}, {"$set": {"speaker": "<b>CEO</b>"}})
    at = app.run()
    hero = next(m.value for m in at.markdown if m.value.startswith('<div class="sd sd-hero'))
    assert "ABC Industries" in hero and "&lt;b&gt;CEO&lt;/b&gt;" in hero


def test_score_trend_is_a_chart_with_a_text_fallback(app, seeded):
    trend = [
        {"quarter": "Q1 FY25", "score": 50.0, "resolved": 1},
        {"quarter": '<i>"Q2"</i>', "score": 66.6, "resolved": 2},
    ]
    seeded.db.scores.update_one({"_id": "ABC"}, {"$set": {"trend": trend}})
    app.session_state["view"] = "Company"
    at = app.run()
    assert not at.exception
    chart = next(m.value for m in at.markdown if 'sd-chart" data-chart' in m.value)
    assert "Q1 FY25 <b>50</b>" in chart  # readable before / without the chart script
    assert "<i>" not in chart and "&lt;i&gt;" in chart  # in the attribute and the fallback


def test_ask_view_offers_suggestions(app):
    app.session_state["view"] = "Ask SayDo"
    at = app.run()
    assert not at.exception
    assert any("missed" in b.label for b in at.button)


def test_effects_script_survives_streamlits_sanitiser():
    """DOMPurify removes a <script> whose text has '<' before a letter, '/' or '!'."""
    import re
    from pathlib import Path

    js = (Path(__file__).parents[1] / "ui" / "effects.js").read_text(encoding="utf-8")
    assert not re.search(r"<[/\w!]", js)
