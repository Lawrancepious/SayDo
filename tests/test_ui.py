"""Smoke tests: every view of the Streamlit app renders against seeded data."""

import pytest
from streamlit.testing.v1 import AppTest

from agents.graph import run_company
from core.db import Store
from tests.test_pipeline import fake_llm


@pytest.fixture
def app(seeded, monkeypatch):
    run_company(seeded, fake_llm(), "ABC")
    monkeypatch.setattr(Store, "from_settings", classmethod(lambda cls, settings=None: seeded))
    return AppTest.from_file("../ui/app.py", default_timeout=30)


def test_leaderboard(app):
    at = app.run()
    assert not at.exception
    assert at.title[0].value.endswith("SayDo")
    assert at.dataframe[0].value["Symbol"].tolist() == ["ABC"]
    assert [m.label for m in at.metric] == [
        "Companies", "Promises tracked", "Checked so far", "Delivered",
    ]  # fmt: skip
    assert at.metric[2].value == "1"


def test_company_view_shows_said_and_did(app):
    app.session_state["view"] = "Company"
    at = app.run()
    assert not at.exception
    assert at.header[0].value == "ABC Industries"
    assert at.metric[0].value == "33"  # credibility of ABC: one missed promise
    text = " ".join(m.value for m in at.markdown)
    assert "Missed" in text and "**:material/fact_check: Did**" in text
    assert "EBITDA margins to reach 20%" in text


def test_status_filter(app):
    app.session_state["view"] = "Company"
    at = app.run()
    open_only = ["open"]
    at.button_group[1].set_value(open_only).run()  # [0] is the view switcher
    text = " ".join(m.value for m in at.markdown)
    assert "Missed" not in text and "Open" in text


def test_ask_view_offers_suggestions(app):
    app.session_state["view"] = "Ask SayDo"
    at = app.run()
    assert not at.exception
    assert any("missed" in b.label for b in at.button)
