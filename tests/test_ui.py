"""Smoke test: the Streamlit app renders every tab against seeded data."""

from streamlit.testing.v1 import AppTest

from agents.graph import run_company
from core.db import Store
from tests.test_pipeline import fake_llm


def test_app_renders(seeded, monkeypatch):
    run_company(seeded, fake_llm(), "ABC")
    monkeypatch.setattr(Store, "from_settings", classmethod(lambda cls, settings=None: seeded))

    at = AppTest.from_file("../ui/app.py", default_timeout=30).run()

    assert not at.exception
    assert at.title[0].value.endswith("SayDo")
    assert len(at.tabs) == 3
    assert at.dataframe[0].value["Symbol"].tolist() == ["ABC"]
    assert at.metric[0].value == "33"  # credibility of ABC: one missed promise
    assert any("Missed" in e.label for e in at.expander)
