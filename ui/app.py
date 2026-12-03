"""SayDo Streamlit app: leaderboard, company timelines and Ask SayDo.

Run with ``make app``. On Streamlit Community Cloud set GEMINI_API_KEY and MONGODB_URI
as app secrets; they are copied into the environment below.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402  (streamlit ships with pandas)
import streamlit as st  # noqa: E402

st.set_page_config(page_title="SayDo", page_icon="🎯", layout="wide")

try:
    for key in ("GEMINI_API_KEY", "MONGODB_URI", "MONGODB_DB"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:  # no secrets.toml locally; the environment / .env is used instead
    pass

from agents.ask import ask  # noqa: E402
from core.db import Store  # noqa: E402
from core.llm import GeminiLLM, LLMError  # noqa: E402

STATUS_LABEL = {
    "kept": "✅ Kept",
    "partially_kept": "🟡 Partially kept",
    "missed": "❌ Missed",
    "pending": "⏳ Pending",
}
DISCLAIMER = (
    "Verdicts are AI-generated and may be wrong; every one links to its source so you can "
    "check it. For research and education only. **Not investment advice.**"
)


@st.cache_resource
def get_store() -> Store:
    return Store.from_settings()


@st.cache_data(ttl=600)
def load_leaderboard() -> list[dict]:
    return get_store().leaderboard()


@st.cache_data(ttl=600)
def load_company(symbol: str) -> tuple[dict | None, list[dict]]:
    store = get_store()
    score = store.get_score(symbol)
    return (score.model_dump(mode="json") if score else None), store.promises_with_verdicts(symbol)


def fmt_score(score: float | None) -> str:
    return "–" if score is None else f"{score:.0f}"


# --------------------------------------------------------------------------- pages


def page_leaderboard(rows: list[dict]) -> None:
    st.header("Credibility leaderboard")
    st.caption(
        "Score = share of due promises kept (partial counts half), smoothed so a short track "
        "record stays near 50. Pending promises don't count yet."
    )
    if not rows:
        st.info("No companies scored yet. Run `make ingest`, `make extract` and `make verify`.")
        return
    df = pd.DataFrame(rows)
    columns = {
        "symbol": "Symbol", "name": "Company", "sector": "Sector", "score": "Score",
        "kept": "Kept", "partially_kept": "Partial", "missed": "Missed", "pending": "Pending",
    }  # fmt: skip
    df = df.rename(columns=columns)[list(columns.values())]
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")
        },
    )


def page_company(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies yet.")
        return
    names = {r["symbol"]: f"{r['name']} ({r['symbol']})" for r in rows}
    symbol = st.selectbox("Company", list(names), format_func=names.get)
    score, promises = load_company(symbol)

    st.header(names[symbol])
    if score:
        cols = st.columns(5)
        cols[0].metric("Credibility", fmt_score(score["score"]))
        cols[1].metric("Kept", score["kept"])
        cols[2].metric("Partially kept", score["partially_kept"])
        cols[3].metric("Missed", score["missed"])
        cols[4].metric("Pending", score["pending"])
        if len(score["trend"]) > 1:
            st.subheader("Score over time")
            trend = pd.DataFrame(score["trend"]).set_index("quarter")[["score"]]
            st.line_chart(trend, y_label="Credibility", x_label="Deadline quarter")

    st.subheader("Promises")
    status_filter = st.multiselect(
        "Show", list(STATUS_LABEL), default=list(STATUS_LABEL), format_func=STATUS_LABEL.get
    )
    shown = 0
    for row in promises:
        p, v = row["promise"], row["verdict"]
        status = v["status"] if v else "pending"
        if status not in status_filter:
            continue
        shown += 1
        repeats = p.get("reiterations") or []
        title = f"{STATUS_LABEL[status]} · {p['metric']}: {p['target']} by {p['deadline_quarter']}"
        if repeats:
            title += f" · said on {len(repeats) + 1} calls"
        with st.expander(title):
            st.markdown(f"**Said on the {p['quarter_made']} call** by {p['speaker']}:")
            st.markdown(f"> {p['quote']}")
            st.markdown(f"[Transcript, page {p['page']}]({p['source_url']})")
            for r in repeats:
                st.markdown(f"**Repeated on the {r['quarter']} call** by {r['speaker']}:")
                st.markdown(f"> {r['quote']}")
                st.markdown(f"[Transcript, page {r['page']}]({r['source_url']})")
            if p["deadline_inferred"]:
                st.caption("No deadline was stated; SayDo checks it four quarters later.")
            if v:
                st.markdown(f"**Verdict:** {STATUS_LABEL[status]}"
                            + (f" — actual: **{v['actual']}**" if v["actual"] else ""))  # fmt: skip
                st.markdown(v["reasoning"])
                if v["evidence_quote"]:
                    st.markdown(f"> {v['evidence_quote']}")
                if v["evidence_url"]:
                    st.markdown(f"[Evidence, page {v['evidence_page']}]({v['evidence_url']})")
            else:
                st.caption(f"Waiting for {p['deadline_quarter']} results.")
    if not shown:
        st.caption("No promises match this filter.")


def page_ask(rows: list[dict]) -> None:
    st.header("Ask SayDo")
    st.caption("Answers come only from SayDo's records of promises and verdicts.")
    if not rows:
        st.info("No companies yet.")
        return
    names = {r["symbol"]: f"{r['name']} ({r['symbol']})" for r in rows}
    symbol = st.selectbox("Company", list(names), format_func=names.get, key="ask_company")

    history = st.session_state.setdefault("chat", [])
    for msg in history:
        st.chat_message(msg["role"]).markdown(msg["content"])

    question = st.chat_input(
        "e.g. What did management promise about margins, and did they deliver?"
    )
    if not question:
        return
    history.append({"role": "user", "content": f"**{symbol}:** {question}"})
    st.chat_message("user").markdown(history[-1]["content"])
    with st.chat_message("assistant"), st.spinner("Reading the records…"):
        try:
            result = ask(get_store(), GeminiLLM(store=get_store()), symbol, question)
            answer = result.answer
            if result.cited_promise_ids:
                answer += (
                    f"\n\n<sub>Based on {len(result.cited_promise_ids)} promise record(s).</sub>"
                )
        except LLMError as exc:
            answer = f"Sorry, the model is unavailable right now ({exc})."
        st.markdown(answer, unsafe_allow_html=True)
    history.append({"role": "assistant", "content": answer})


# --------------------------------------------------------------------------- layout

st.title("🎯 SayDo")
st.markdown(
    "**Do company leaders keep their promises?** Earnings-call promises, checked against results."
)

try:
    leaderboard_rows = load_leaderboard()
except Exception as exc:
    st.error(f"Could not reach the database: {exc}")
    st.stop()

tab_board, tab_company, tab_ask = st.tabs(["Leaderboard", "Company timeline", "Ask SayDo"])
with tab_board:
    page_leaderboard(leaderboard_rows)
with tab_company:
    page_company(leaderboard_rows)
with tab_ask:
    page_ask(leaderboard_rows)

st.divider()
st.caption(DISCLAIMER)
