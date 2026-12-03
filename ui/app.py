"""SayDo Streamlit app: leaderboard, company promise tracker and Ask SayDo.

Run with ``make app``. On Streamlit Community Cloud set GEMINI_API_KEY and MONGODB_URI
as app secrets; they are copied into the environment below.
"""

import logging
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402  (streamlit ships with pandas)
import streamlit as st  # noqa: E402

st.set_page_config(page_title="SayDo", page_icon="🎯", layout="wide")

try:
    for key in ("GEMINI_API_KEY", "MONGODB_URI", "MONGODB_DB", "GEMINI_MODEL_FLASH",
                "GEMINI_MODEL_LITE"):  # fmt: skip
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:  # no secrets.toml locally; the environment / .env is used instead
    pass

from agents.ask import ask  # noqa: E402
from core.db import Store  # noqa: E402
from core.llm import GeminiLLM, LLMError  # noqa: E402
from core.periods import Quarter, parse_quarter  # noqa: E402

log = logging.getLogger("saydo.ui")

# Display status -> (label, badge colour, icon). "unverified" means SayDo checked the
# promise after its deadline but the documents didn't settle it; "open" means not checked.
STATUS = {
    "kept": ("Kept", "green", ":material/check_circle:"),
    "partially_kept": ("Partially kept", "orange", ":material/incomplete_circle:"),
    "missed": ("Missed", "red", ":material/cancel:"),
    "unverified": ("Unverified", "violet", ":material/help:"),
    "open": ("Open", "gray", ":material/schedule:"),
}
SUGGESTIONS = [
    "Which promises were missed, and by how much?",
    "What did management promise about margins?",
    "Which promises are still open?",
]
DISCLAIMER = (
    "Verdicts are AI-generated and may be wrong; every one links to its source so you can "
    "check it. For research and education only. **Not investment advice.**"
)
VIEWS = ["Leaderboard", "Company", "Ask SayDo"]


# --------------------------------------------------------------------------- data


@st.cache_resource
def get_store() -> Store:
    return Store.from_settings()


@st.cache_resource
def get_llm() -> GeminiLLM:
    return GeminiLLM(store=get_store())


@st.cache_data(ttl=600)
def load_leaderboard() -> list[dict]:
    return get_store().leaderboard()


@st.cache_data(ttl=600)
def load_company(symbol: str) -> tuple[dict | None, list[dict]]:
    store = get_store()
    score = store.get_score(symbol)
    return (score.model_dump(mode="json") if score else None), store.promises_with_verdicts(symbol)


# --------------------------------------------------------------------------- helpers

_MD_SPECIAL = re.compile(r"([\\`*_\[\]$<>#|~])")


def esc(text: str | None) -> str:
    """Show text literally: '$' would start LaTeX and '*' italics in Streamlit markdown."""
    return _MD_SPECIAL.sub(r"\\\1", text or "")


def display_status(row: dict) -> str:
    v = row["verdict"]
    if v is None:
        return "open"
    return "unverified" if v["status"] == "pending" else v["status"]


def badge(status: str) -> str:
    label, color, icon = STATUS[status]
    return f":{color}-badge[{icon} {label}]"


def resolved(score: dict) -> int:
    return score["kept"] + score["partially_kept"] + score["missed"]


def fmt_score(score: float | None) -> str:
    return "–" if score is None else f"{score:.0f}"


def sample_note(n: int) -> str:
    if n == 0:
        return "No promise has reached its deadline yet."
    note = f"Based on {n} checked promise{'s' if n != 1 else ''}."
    return note + (" An early read: the score starts at 50 and moves as more are checked."
                   if n < 5 else "")  # fmt: skip


def company_names(rows: list[dict]) -> dict[str, str]:
    return {r["symbol"]: f"{r['name']} ({r['symbol']})" for r in rows}


def pick_company(rows: list[dict], key: str) -> str:
    """Company selector shared by the Company and Ask views (remembered across them)."""
    names = company_names(rows)
    symbols = list(names)
    current = st.session_state.get("symbol")
    index = symbols.index(current) if current in symbols else 0
    symbol = st.selectbox("Company", symbols, index=index, format_func=names.get, key=key)
    st.session_state.symbol = symbol
    return symbol


def _quarter_key(text: str) -> tuple[int, int]:
    q = parse_quarter(text)
    return (q.fy, q.q) if isinstance(q, Quarter) else (0, 0)


# --------------------------------------------------------------------------- views


def _open_selected_company(rows: list[dict]) -> None:
    selected = st.session_state.board.selection.rows
    if selected:
        st.session_state.symbol = rows[selected[0]]["symbol"]
        st.session_state.view = "Company"


def view_leaderboard(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies scored yet. Run `make ingest`, `make extract` and `make verify`.")
        return

    total = {k: sum(r[k] for r in rows) for k in ("kept", "partially_kept", "missed", "pending")}
    checked = resolved(total)
    cols = st.columns(4)
    cols[0].metric("Companies", len(rows))
    cols[1].metric("Promises tracked", checked + total["pending"])
    cols[2].metric("Checked so far", checked)
    cols[3].metric(
        "Delivered",
        f"{100 * (total['kept'] + 0.5 * total['partially_kept']) / checked:.0f}%"
        if checked else "–",
        help="Share of checked promises that were kept (partially kept counts half).",
    )  # fmt: skip

    st.subheader("Credibility leaderboard")
    df = pd.DataFrame(rows)
    df["checked"] = df["kept"] + df["partially_kept"] + df["missed"]
    columns = {
        "name": "Company", "symbol": "Symbol", "sector": "Sector", "score": "Score",
        "checked": "Checked", "kept": "Kept", "partially_kept": "Partial",
        "missed": "Missed", "pending": "Open",
    }  # fmt: skip
    df = df.rename(columns=columns)[list(columns.values())]
    st.dataframe(
        df,
        key="board",
        hide_index=True,
        on_select=lambda: _open_selected_company(rows),
        selection_mode="single-row",
        column_config={
            "Score": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.0f",
                help="0–100. Kept = 1, partially kept = 0.5, missed = 0, smoothed toward 50 "
                "so a short track record can't swing to an extreme.",
            ),
            "Checked": st.column_config.NumberColumn(help="Promises past their deadline."),
            "Open": st.column_config.NumberColumn(help="Not yet due, or not yet settled."),
        },
    )  # fmt: skip
    st.caption("Select a row to see that company's promises.")

    with st.expander("How SayDo works"):
        st.markdown(
            "1. **Read** each earnings-call transcript and pick out specific, checkable "
            "promises: a number or an action, with a deadline.\n"
            "2. **Check the quote** word for word against the transcript. Anything that "
            "can't be found is thrown away.\n"
            "3. **Verify** each promise against the results for its deadline quarter, "
            "quoting the evidence.\n"
            "4. **Score** management: the share of due promises kept, partial counting "
            "half. A promise repeated on later calls counts once."
        )


def headline(p: dict) -> str:
    """'Operating margin: 26% to 28%', or just the target when it already names the metric."""
    metric, target = p["metric"].strip(), p["target"].strip()
    text = target if metric.lower() in target.lower() else f"{metric}: {target}"
    return text[:1].upper() + text[1:]


def promise_card(row: dict) -> None:
    p, v = row["promise"], row["verdict"]
    status = display_status(row)
    repeats = p.get("reiterations") or []
    with st.container(border=True):
        tags = [badge(status), f":gray-badge[Due {p['deadline_quarter']}]"]
        if p.get("category") and p["category"] != "other":
            tags.append(f":blue-badge[{p['category'].replace('_', ' ')}]")
        if repeats:
            tags.append(f":gray-badge[:material/repeat: said on {len(repeats) + 1} calls]")
        st.markdown(" ".join(tags))
        st.markdown(f"#### {esc(headline(p))}")

        said, did = st.columns(2, gap="large")
        with said:
            st.markdown("**:material/record_voice_over: Said**")
            st.markdown(f"> {esc(p['quote'])}")
            st.caption(
                f"{esc(p['speaker'])}, {p['quarter_made']} call · "
                f"[transcript p.{p['page']}]({p['source_url']})"
            )
            if p.get("deadline_inferred"):
                st.caption("No deadline was stated, so SayDo checks it a year later.")
            for r in repeats:
                st.markdown(f"> {esc(r['quote'])}")
                st.caption(
                    f"Repeated by {esc(r['speaker'])}, {r['quarter']} call · "
                    f"[transcript p.{r['page']}]({r['source_url']})"
                )
        with did:
            st.markdown("**:material/fact_check: Did**")
            if v is None:
                st.markdown(f"Checked once the {p['deadline_quarter']} results are out.")
            else:
                if v.get("actual"):
                    st.markdown(f"**Actual:** {esc(v['actual'])}")
                st.markdown(esc(v["reasoning"]))
                if v.get("evidence_quote"):
                    st.markdown(f"> {esc(v['evidence_quote'])}")
                if v.get("evidence_url"):
                    st.caption(f"[Evidence p.{v['evidence_page']}]({v['evidence_url']})")
                st.caption(
                    f"Checked {str(v['checked_at'])[:10]} · confidence {v['confidence']:.0%}"
                )


def view_company(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies yet.")
        return
    symbol = pick_company(rows, key="company_pick")
    company = next(r for r in rows if r["symbol"] == symbol)
    score, promises = load_company(symbol)

    st.header(company["name"])
    meta = [symbol] + ([company["sector"]] if company.get("sector") else [])
    if score:
        meta.append(f"updated {str(score['updated_at'])[:10]}")
    st.caption(" · ".join(meta))

    if score:
        cols = st.columns(5)
        cols[0].metric("Credibility", fmt_score(score["score"]), help=sample_note(resolved(score)))
        cols[1].metric("Kept", score["kept"])
        cols[2].metric("Partially kept", score["partially_kept"])
        cols[3].metric("Missed", score["missed"])
        cols[4].metric("Open", score["pending"])
        st.caption(sample_note(resolved(score)))
        if len(score["trend"]) > 1:
            trend = pd.DataFrame(score["trend"]).set_index("quarter")[["score"]]
            st.line_chart(trend, y_label="Credibility", x_label="Deadline quarter", height=220)

    st.subheader(f"Promises ({len(promises)})")
    if not promises:
        st.info("No promises extracted yet.")
        return
    present = [s for s in STATUS if any(display_status(r) == s for r in promises)]
    categories = sorted({r["promise"].get("category") or "other" for r in promises})
    f1, f2, f3 = st.columns([3, 1, 1])
    chosen = f1.pills(
        "Status", present, default=present, selection_mode="multi",
        format_func=lambda s: STATUS[s][0], key=f"status_{symbol}",
    ) or present  # fmt: skip
    category = f2.selectbox(
        "Category", ["all", *categories], format_func=lambda c: c.replace("_", " ").capitalize(),
        key=f"category_{symbol}",
    )  # fmt: skip
    order = f3.selectbox("Sort by", ["Deadline", "Call"], key=f"order_{symbol}")

    shown = [
        r for r in promises
        if display_status(r) in chosen
        and category in ("all", r["promise"].get("category") or "other")
    ]  # fmt: skip
    field = "deadline_quarter" if order == "Deadline" else "quarter_made"
    shown.sort(key=lambda r: _quarter_key(r["promise"][field]), reverse=True)
    for row in shown:
        promise_card(row)
    if not shown:
        st.caption("No promises match these filters.")


def _source_lines(ids: list[str], promises: list[dict]) -> str:
    by_id = {r["promise"]["id"]: r for r in promises}
    lines = []
    for pid in ids:
        if row := by_id.get(pid):
            p = row["promise"]
            lines.append(
                f"- {badge(display_status(row))} {esc(p['metric'])} → {esc(p['target'])} "
                f"({p['quarter_made']} call, [p.{p['page']}]({p['source_url']}))"
            )
    return "\n".join(lines)


def view_ask(rows: list[dict]) -> None:
    st.caption("Answers come only from SayDo's records of promises and verdicts, with sources.")
    if not rows:
        st.info("No companies yet.")
        return
    top, clear = st.columns([5, 1], vertical_alignment="bottom")
    with top:
        symbol = pick_company(rows, key="ask_pick")
    chats = st.session_state.setdefault("chats", {})
    history = chats.setdefault(symbol, [])
    if clear.button("Clear chat", icon=":material/delete:", disabled=not history):
        history.clear()

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources ({msg['sources'].count(chr(10)) + 1})"):
                    st.markdown(msg["sources"])

    question = st.chat_input(f"Ask about {symbol}'s promises…")
    if not history and not question:
        st.caption("Try one of these:")
        cols = st.columns(len(SUGGESTIONS))
        for i, (col, text) in enumerate(zip(cols, SUGGESTIONS, strict=True)):
            if col.button(text, key=f"suggest_{i}", width="stretch"):
                question = text
    if not question:
        return

    history.append({"role": "user", "content": esc(question)})
    with st.chat_message("user"):
        st.markdown(esc(question))
    with st.chat_message("assistant"), st.spinner("Reading the records…"):
        sources = ""
        try:
            result = ask(get_store(), get_llm(), symbol, question)
            answer = esc(result.answer)
            sources = _source_lines(result.cited_promise_ids, load_company(symbol)[1])
        except LLMError as exc:
            log.warning("ask failed: %s", exc)
            answer = "The AI model is busy or over its daily limit right now. Try again later."
        st.markdown(answer)
        if sources:
            with st.expander(f"Sources ({sources.count(chr(10)) + 1})"):
                st.markdown(sources)
    history.append({"role": "assistant", "content": answer, "sources": sources})


# --------------------------------------------------------------------------- layout

head, nav = st.columns([3, 2], vertical_alignment="center")
with head:
    st.title("🎯 SayDo")
    st.markdown("**Do company leaders keep their promises?** "
                "Earnings-call promises, checked against the results.")  # fmt: skip
st.session_state.setdefault("view", VIEWS[0])  # set here, not via default=, so a
with nav:  # leaderboard click can switch views from its callback
    st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed", width="stretch")

try:
    leaderboard_rows = load_leaderboard()
except Exception:
    log.exception("database unavailable")
    st.error("SayDo can't reach its database right now. Please try again in a few minutes.")
    st.stop()

view = st.session_state.get("view") or VIEWS[0]
if view == "Company":
    view_company(leaderboard_rows)
elif view == "Ask SayDo":
    view_ask(leaderboard_rows)
else:
    view_leaderboard(leaderboard_rows)

st.divider()
st.caption(DISCLAIMER)
