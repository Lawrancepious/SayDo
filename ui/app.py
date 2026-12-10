"""SayDo Streamlit app: leaderboard, company promise tracker and Ask SayDo.

Run with ``make app``. On Streamlit Community Cloud set GEMINI_API_KEY and MONGODB_URI
as app secrets; they are copied into the environment below.

Custom elements are plain HTML styled by ``ui/styles.css``. All text from the database
goes through ``esc`` before it is put into HTML.
"""

import html
import json
import logging
import os
import sys
from itertools import chain, zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SayDo · Do leaders keep their promises?", page_icon="🎯",
                   layout="wide")  # fmt: skip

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
CSS = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
EFFECTS_JS = (Path(__file__).parent / "effects.js").read_text(encoding="utf-8")

# Display status -> (label, symbol, mark colour, badge background, badge text colour).
# Mark colours are the reference status palette; badge text uses darker inks for contrast.
# "unverified": checked after the deadline but the documents didn't settle it.
# "open": not checked yet.
STATUS = {
    "kept": ("Kept", "✓", "#0aac23", "#e7f7ea", "#006c10"),
    "partially_kept": ("Partially kept", "◐", "#fbb315", "#fff5db", "#8a5a00"),
    "missed": ("Missed", "✕", "#dc3c3d", "#fdecec", "#b42318"),
    "unverified": ("Unverified", "?", "#7c5cfc", "#f1eeff", "#5b3fd6"),
    "open": ("Open", "◷", "#a3adbf", "#f1f3f7", "#475569"),
}
SUGGESTIONS = [
    "Which promises were missed?",
    "What was promised on margins?",
    "What is still open?",
]
DISCLAIMER = (
    "Verdicts are AI-generated and may be wrong; every one links to its source so you can "
    "check it. For research and education only. <b>Not investment advice.</b>"
)
VIEWS = ["Leaderboard", "Company", "Ask SayDo"]

_ICON = {
    "building": '<path d="M3 21h18M5 21V7l7-4 7 4v14M9 10h1M9 14h1M14 10h1M14 14h1"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
    '<circle cx="12" cy="12" r="1"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "logo": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
}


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


# --------------------------------------------------------------------------- html helpers


def esc(text) -> str:
    """Escape for HTML, on one line (a blank line would end the HTML block in markdown)."""
    return html.escape(" ".join(str(text or "").split()))


def show(*parts: str) -> None:
    st.markdown("".join(parts), unsafe_allow_html=True)


def icon(name: str, size: int = 20, color: str = "currentColor") -> str:
    return (
        f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{_ICON[name]}</svg>"
    )


def link(url: str, text: str) -> str:
    return f'<a href="{esc(url)}" target="_blank" rel="noopener">{esc(text)} ↗</a>'


def count(value: int, suffix: str = "") -> str:
    """A number that counts up on load; the real value stays in the text for readers."""
    return (
        f'<span class="sd-num" style="--n:{int(value)}" aria-hidden="true"></span>{suffix}'
        f'<span class="sd-sr">{int(value)}{suffix}</span>'
    )


def badge(status: str) -> str:
    label, symbol, _, bg, ink = STATUS[status]
    return f'<span class="sd-badge" style="background:{bg};color:{ink}">{symbol} {label}</span>'


def ring(score: float | None, size: str = "") -> str:
    color = record(score)[1]
    value = 0 if score is None else round(score)
    center = count(value) if score is not None else "–"
    return (
        f'<div class="sd-ring {size}" style="--p:{value};--c:{color}">'
        f'<div class="sd-ring-in"><b>{center}</b><small>score</small></div></div>'
    )


def status_bar(counts: dict[str, int]) -> str:
    total = sum(counts.values()) or 1
    segments = "".join(
        f'<span style="width:{100 * n / total:.2f}%;background:{STATUS[s][2]}" '
        f'title="{STATUS[s][0]}: {n}"></span>'
        for s, n in counts.items()
        if n
    )
    legend = "".join(
        f'<span><i style="background:{STATUS[s][2]}"></i>{STATUS[s][0]} <b>{n}</b></span>'
        for s, n in counts.items()
    )
    return f'<div class="sd-bar">{segments}</div><div class="sd-legend">{legend}</div>'


def section(title: str, note: str = "") -> None:
    show(f'<div class="sd sd-section">{title}<small>{note}</small></div>')


# --------------------------------------------------------------------------- logic helpers


def display_status(row: dict) -> str:
    v = row["verdict"]
    if v is None:
        return "open"
    return "unverified" if v["status"] == "pending" else v["status"]


def resolved(score: dict) -> int:
    return score["kept"] + score["partially_kept"] + score["missed"]


def record(score: float | None) -> tuple[str, str]:
    """A plain-words reading of the score and the ring colour."""
    if score is None:
        return "Not scored yet", STATUS["open"][2]
    if score >= 70:
        return "Strong track record", STATUS["kept"][2]
    if score >= 40:
        return "Mixed track record", STATUS["partially_kept"][2]
    return "Weak track record", STATUS["missed"][2]


def sample_note(n: int) -> str:
    if n == 0:
        return "No promise has reached its deadline yet."
    note = f"Based on {n} checked promise{'s' if n != 1 else ''}."
    if n < 5:
        note += " An early read: the score starts at 50 and moves as more are checked."
    return note


def counts_for(score: dict, promises: list[dict] | None = None) -> dict[str, int]:
    """Per display status. With the promise list, 'pending' splits into unverified/open."""
    out = {"kept": score["kept"], "partially_kept": score["partially_kept"],
           "missed": score["missed"], "unverified": 0, "open": score["pending"]}  # fmt: skip
    if promises is not None:
        out["unverified"] = sum(display_status(r) == "unverified" for r in promises)
        out["open"] = sum(display_status(r) == "open" for r in promises)
    return out


def headline(p: dict) -> str:
    """'Operating margin: 26% to 28%', or just the target when it already names the metric."""
    metric, target = p["metric"].strip(), p["target"].strip()
    text = target if metric.lower() in target.lower() else f"{metric}: {target}"
    return text[:1].upper() + text[1:]


def pick_company(rows: list[dict], key: str) -> str:
    """Company selector shared by the Company and Ask views (remembered across them)."""
    names = {r["symbol"]: f"{r['name']} ({r['symbol']})" for r in rows}
    symbols = list(names)
    current = st.session_state.get("symbol")
    index = symbols.index(current) if current in symbols else 0
    symbol = st.selectbox("Company", symbols, index=index, format_func=names.get, key=key)
    st.session_state.symbol = symbol
    return symbol


def open_company(symbol: str) -> None:
    st.session_state.symbol = symbol
    st.session_state.view = "Company"


def _quarter_key(text: str) -> tuple[int, int]:
    q = parse_quarter(text)
    return (q.fy, q.q) if isinstance(q, Quarter) else (0, 0)


# --------------------------------------------------------------------------- views


def short(text: str, limit: int = 130) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def hero_quotes(rows: list[dict], limit: int = 10) -> list[tuple[str, str, str]]:
    """(quote, speaker, company) for the hero's quote wall, taking turns across companies."""
    try:
        per_company = [
            [(r["promise"]["quote"], r["promise"]["speaker"], c["name"])
             for r in load_company(c["symbol"])[1]]
            for c in rows[:6]
        ]  # fmt: skip
    except Exception:
        log.exception("hero quotes unavailable")
        return []
    turns = chain.from_iterable(zip_longest(*per_company))
    return [q for q in turns if q][:limit]


def hero(quotes: list[tuple[str, str, str]]) -> None:
    """The quote wall is drawn twice: faint, and lit inside the flashlight (effects.js)."""
    wall = "".join(
        f"<p>&ldquo;{esc(short(q))}&rdquo;<cite>{esc(who)}, {esc(company)}</cite></p>"
        for q, who, company in quotes
    )
    show(
        '<div class="sd sd-hero">',
        f'<div class="sd-wall" aria-hidden="true">{wall}</div>',
        f'<div class="sd-wall sd-wall-lit" aria-hidden="true">{wall}</div>',
        '<div class="sd-hero-body">',
        f'<div class="sd-brand"><div class="sd-logo">{icon("logo", 20, "#fff")}</div>SayDo</div>',
        '<div class="sd-title" role="heading" aria-level="1">'
        "Do company leaders keep their promises?</div>",
        '<div class="sd-tagline">Promises from earnings calls, quoted word for word and '
        "checked against the results that followed.</div>",
        '<div class="sd-chips"><span class="sd-chip-h"><span class="sd-live"></span>'
        "Updated daily from BSE filings</span>",
        '<span class="sd-chip-h">Every quote checked against the source</span>',
        '<span class="sd-chip-h">Verdicts cite their evidence</span></div>',
        "</div></div>",
    )


def effects() -> None:
    """Pointer effects and charts (ui/effects.js). Static code only: never put data in it."""
    st.html(f'<span class="sd-fx" hidden></span><script>{EFFECTS_JS}</script>',
            unsafe_allow_javascript=True)  # fmt: skip


def trend_chart(trend: list[dict]) -> None:
    """Score over time, drawn by ECharts; the plain-text row is shown until (or if not) it draws."""
    data = {"q": [str(t["quarter"]) for t in trend], "s": [round(t["score"]) for t in trend]}
    fallback = "".join(
        f"<span>{esc(q)} <b>{n}</b></span>" for q, n in zip(data["q"], data["s"], strict=True)
    )
    show(
        f'<div class="sd sd-card sd-chart" data-chart="{esc(json.dumps(data))}">',
        '<div class="sd-chart-canvas" role="img" aria-label="Credibility score by deadline '
        f'quarter"></div><div class="sd-chart-fallback">{fallback}</div></div>',
    )


def kpi(i: int, name: str, label: str, value: str, help_text: str = "") -> str:
    return (
        f'<div class="sd-card sd-anim" style="--i:{i}" title="{esc(help_text)}">'
        f'<div class="sd-ico">{icon(name)}</div><div class="sd-val">{value}</div>'
        f'<div class="sd-lbl">{label}</div></div>'
    )


def view_leaderboard(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies scored yet. Run `make ingest`, `make extract` and `make verify`.")
        return

    total = {k: sum(r[k] for r in rows) for k in ("kept", "partially_kept", "missed", "pending")}
    checked = resolved(total)
    delivered = (
        count(round(100 * (total["kept"] + 0.5 * total["partially_kept"]) / checked), "%")
        if checked
        else "–"
    )
    show(
        '<div class="sd sd-kpis">',
        kpi(0, "building", "Companies tracked", count(len(rows))),
        kpi(1, "list", "Promises tracked", count(checked + total["pending"])),
        kpi(2, "clock", "Past their deadline", count(checked)),
        kpi(
            3,
            "check",
            "Delivered",
            delivered,
            "Share of checked promises kept; partially kept counts half.",
        ),  # fmt: skip
        "</div>",
    )

    section("Credibility leaderboard", "Ranked by score. Open a company to see every promise.")
    per_row = 3
    for start in range(0, len(rows), per_row):
        cols = st.columns(per_row, gap="medium")
        for offset, (col, r) in enumerate(zip(cols, rows[start : start + per_row], strict=False)):
            rank = start + offset + 1
            label, color = record(r["score"])
            n = resolved(r)
            meta = " · ".join(esc(x) for x in (r["symbol"], r.get("sector")) if x)
            with col:
                show(
                    f'<div class="sd sd-card sd-co sd-anim" style="--i:{rank + 3}">',
                    '<div class="sd-co-top"><div>',
                    f'<span class="sd-rank">#{rank}</span>',
                    f'<div class="sd-co-name">{esc(r["name"])}</div>',
                    f'<div class="sd-co-meta">{meta}</div>',
                    f'<div class="sd-record" style="color:{color}">{label}</div>',
                    f'<div class="sd-co-meta">{n} checked · {r["pending"]} not yet settled</div>',
                    f"</div>{ring(r['score'])}</div>",
                    f"<div>{status_bar(counts_for(r, load_company(r['symbol'])[1]))}</div>",
                    "</div>",
                )
                st.button(
                    "View promises", key=f"open_{r['symbol']}", on_click=open_company,
                    args=(r["symbol"],), icon=":material/arrow_forward:", width="stretch",
                )  # fmt: skip

    section("How SayDo works")
    steps = [
        ("Read", "Pick out specific, checkable promises from each earnings-call transcript."),
        (
            "Quote-check",
            "Match every quote word for word against the transcript; "
            "anything not found is dropped.",
        ),  # fmt: skip
        ("Verify", "Check each promise against the results for its deadline, citing evidence."),
        ("Score", "Share of due promises kept, partial counts half. Repeats count once."),
    ]
    show(
        '<div class="sd sd-steps">',
        *(
            f'<div class="sd-card sd-step sd-anim" style="--i:{i + 6}">'
            f'<div class="sd-step-n">{i + 1}</div><b>{t}</b><div class="t">{d}</div></div>'
            for i, (t, d) in enumerate(steps)
        ),
        "</div>",
    )


def promise_card(row: dict, i: int) -> str:
    p, v = row["promise"], row["verdict"]
    status = display_status(row)
    repeats = p.get("reiterations") or []

    tags = [badge(status), f'<span class="sd-pill">Due {esc(p["deadline_quarter"])}</span>']
    if p.get("category") and p["category"] != "other":
        tags.append(f'<span class="sd-pill">{esc(p["category"].replace("_", " "))}</span>')
    if repeats:
        tags.append(f'<span class="sd-pill">↻ said on {len(repeats) + 1} calls</span>')

    said = [
        '<div class="sd-lab">Said</div>',
        f'<div class="sd-quote">{esc(p["quote"])}</div>',
        f'<div class="sd-meta">{esc(p["speaker"])}, {esc(p["quarter_made"])} call · '
        f"{link(p['source_url'], 'transcript p.' + str(p['page']))}</div>",
    ]
    for r in repeats:
        said += [
            f'<div class="sd-quote">{esc(r["quote"])}</div>',
            f'<div class="sd-meta">Repeated by {esc(r["speaker"])}, {esc(r["quarter"])} call · '
            f"{link(r['source_url'], 'transcript p.' + str(r['page']))}</div>",
        ]
    if p.get("deadline_inferred"):
        said.append('<div class="sd-meta">No deadline was stated, so SayDo checks it a year '
                    "later.</div>")  # fmt: skip

    did = ['<div class="sd-lab">Did</div>']
    if v is None:
        did.append(
            f'<div class="sd-wait">{icon("clock", 18)} Checked once the '
            f"{esc(p['deadline_quarter'])} results are out.</div>"
        )
    else:
        if v.get("actual"):
            did.append(f'<div class="sd-actual">Actual: <b>{esc(v["actual"])}</b></div>')
        did.append(f'<div class="sd-reason">{esc(v["reasoning"])}</div>')
        if v.get("evidence_quote"):
            did.append(f'<div class="sd-quote">{esc(v["evidence_quote"])}</div>')
        evidence = (
            link(v["evidence_url"], "evidence p." + str(v["evidence_page"])) + " · "
            if v.get("evidence_url")
            else ""
        )
        conf = round(100 * float(v["confidence"]))
        did.append(
            f'<div class="sd-meta">{evidence}checked {esc(str(v["checked_at"])[:10])} · '
            f'confidence {conf}%<span class="sd-conf"><span style="width:{conf}%"></span>'
            "</span></div>"
        )

    return (
        f'<div class="sd sd-card sd-promise sd-anim" style="--accent:{STATUS[status][2]};'
        f'--i:{min(i, 8)}"><div class="sd-tags">{"".join(tags)}</div>'
        f'<div class="sd-h">{esc(headline(p))}</div>'
        f'<div class="sd-grid"><div>{"".join(said)}</div><div>{"".join(did)}</div></div></div>'
    )


def view_company(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies yet.")
        return
    symbol = pick_company(rows, key="company_pick")
    company = next(r for r in rows if r["symbol"] == symbol)
    score, promises = load_company(symbol)

    meta = [esc(symbol)] + ([esc(company["sector"])] if company.get("sector") else [])
    if score:
        meta.append(f"updated {esc(str(score['updated_at'])[:10])}")
        label, color = record(score["score"])
        show(
            '<div class="sd sd-card sd-anim" style="margin-top:6px">',
            '<div class="sd-head"><div style="flex:1;min-width:0">',
            f'<div class="sd-head-name">{esc(company["name"])}</div>',
            f'<div class="sd-co-meta">{" · ".join(meta)}</div>',
            f'<div class="sd-record" style="color:{color};font-size:.92rem">{label}</div>',
            f'<div style="margin-top:16px">{status_bar(counts_for(score, promises))}</div>',
            f'<div class="sd-note">{sample_note(resolved(score))}</div>',
            f"</div>{ring(score['score'], 'lg')}</div></div>",
        )
        if len(score["trend"]) > 1:
            section("Score over time", "by the quarter promises fell due")
            trend_chart(score["trend"])
    else:
        show(f'<div class="sd sd-head-name">{esc(company["name"])}</div>')

    section("Promises", f"{len(promises)} tracked")
    if not promises:
        st.info("No promises extracted yet.")
        return
    present = [s for s in STATUS if any(display_status(r) == s for r in promises)]
    categories = sorted({r["promise"].get("category") or "other" for r in promises})
    f1, f2, f3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    chosen = f1.pills(
        "Status", present, default=present, selection_mode="multi",
        format_func=lambda s: f"{STATUS[s][1]} {STATUS[s][0]}", key=f"status_{symbol}",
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
    for i, row in enumerate(shown):
        show(promise_card(row, i))
    if not shown:
        st.caption("No promises match these filters.")


def _sources_html(ids: list[str], promises: list[dict]) -> str:
    by_id = {r["promise"]["id"]: r for r in promises}
    items = []
    for pid in ids:
        if row := by_id.get(pid):
            p = row["promise"]
            items.append(
                f'<div class="sd-src">{badge(display_status(row))}<b>{esc(headline(p))}</b>'
                f'<span class="sd-co-meta">{esc(p["quarter_made"])} call · '
                f"{link(p['source_url'], 'p.' + str(p['page']))}</span></div>"
            )
    return f'<div class="sd">{"".join(items)}</div>' if items else ""


def _render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.text(msg["content"])
        else:
            st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources", icon=":material/link:"):
                show(msg["sources"])


def view_ask(rows: list[dict]) -> None:
    if not rows:
        st.info("No companies yet.")
        return
    top, clear = st.columns([5, 1], vertical_alignment="bottom")
    with top:
        symbol = pick_company(rows, key="ask_pick")
    chats = st.session_state.setdefault("chats", {})
    history = chats.setdefault(symbol, [])
    if clear.button("Clear chat", icon=":material/delete:", disabled=not history,
                    width="stretch"):  # fmt: skip
        history.clear()
    st.caption("Answers come only from SayDo's records of promises and verdicts, with sources.")

    for msg in history:
        _render_message(msg)

    question = st.chat_input(f"Ask about {symbol}'s promises…")
    if not history and not question:
        cols = st.columns(len(SUGGESTIONS))
        for i, (col, text) in enumerate(zip(cols, SUGGESTIONS, strict=True)):
            if col.button(text, key=f"suggest_{i}", icon=":material/auto_awesome:",
                          width="stretch"):  # fmt: skip
                question = text
    if not question:
        return

    history.append({"role": "user", "content": question})
    _render_message(history[-1])
    with st.spinner("Reading the records…"):
        sources = ""
        try:
            result = ask(get_store(), get_llm(), symbol, question)
            answer = result.answer.replace("$", r"\$")
            sources = _sources_html(result.cited_promise_ids, load_company(symbol)[1])
        except LLMError as exc:
            log.warning("ask failed: %s", exc)
            answer = "The AI model is busy or over its daily limit right now. Try again later."
    history.append({"role": "assistant", "content": answer, "sources": sources})
    _render_message(history[-1])


# --------------------------------------------------------------------------- layout

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
try:
    leaderboard_rows = load_leaderboard()
except Exception:
    log.exception("database unavailable")
    leaderboard_rows = None
hero(hero_quotes(leaderboard_rows or []))
effects()

st.session_state.setdefault("view", VIEWS[0])  # set here, not via default=, so a
st.segmented_control(  # button can switch views from its callback
    "View", VIEWS, key="view", label_visibility="collapsed"
)

if leaderboard_rows is None:
    st.error("SayDo can't reach its database right now. Try again in a few minutes.")
    st.stop()

view = st.session_state.get("view") or VIEWS[0]
if view == "Company":
    view_company(leaderboard_rows)
elif view == "Ask SayDo":
    view_ask(leaderboard_rows)
else:
    view_leaderboard(leaderboard_rows)

show(f'<div class="sd sd-foot">{DISCLAIMER}</div>')
