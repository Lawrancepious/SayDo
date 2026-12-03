from fastapi.testclient import TestClient

from agents.ask import relevant_rows
from agents.graph import run_company
from api.main import app, get_llm, get_store
from core.schemas import AskResult
from tests.test_pipeline import fake_llm


def _client(store, llm) -> TestClient:
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_llm] = lambda: llm
    return TestClient(app)


def test_api_endpoints(seeded):
    llm = fake_llm()
    run_company(seeded, llm, "ABC")
    promise_ids = [p.id for p in seeded.list_promises("ABC")]
    llm.responses["ask"] = AskResult(
        answer="Margins reached 17.8%, short of 20%.",
        cited_promise_ids=[promise_ids[0], "not-a-real-id"],
    )
    client = _client(seeded, llm)
    try:
        assert client.get("/health").json() == {"status": "ok"}

        board = client.get("/leaderboard").json()
        assert board[0]["symbol"] == "ABC" and board[0]["missed"] == 1

        company = client.get("/companies/abc").json()
        assert company["name"] == "ABC Industries"
        assert all("pages" not in d for d in company["documents"])
        assert client.get("/companies/XYZ").status_code == 404

        assert len(client.get("/companies/ABC/promises").json()) == 2
        missed = client.get("/companies/ABC/promises", params={"status": "missed"}).json()
        assert [r["verdict"]["actual"] for r in missed] == ["17.8%"]

        answer = client.post("/ask", json={"company": "ABC", "question": "Margins?"}).json()
        assert answer["cited_promise_ids"] == [promise_ids[0]]  # unknown ids are dropped
    finally:
        app.dependency_overrides.clear()


def test_relevant_rows_prefers_matching_promises():
    rows = [
        {"promise": {"metric": f"metric {i}", "target": "t", "category": "other", "quote": "q"}}
        for i in range(5)
    ]
    rows.append(
        {"promise": {"metric": "Export revenue", "target": "30%", "category": "revenue",
                     "quote": "exports will grow"}}
    )  # fmt: skip
    top = relevant_rows(rows, "What did they say about exports?", limit=1)
    assert top[0]["promise"]["metric"] == "Export revenue"
