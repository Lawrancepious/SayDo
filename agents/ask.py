"""Ask SayDo: answer questions about a company's promises from the stored records only."""

import re

from agents.prompts import ASK_PROMPT, ASK_SYSTEM
from core.db import Store
from core.llm import LLM
from core.schemas import AskResult

MAX_RECORDS = 60
_WORD = re.compile(r"[a-z0-9]+")
# fmt: off
_STOP = {
    "a", "an", "and", "are", "did", "do", "does", "for", "from", "in", "is", "it", "of", "on",
    "or", "the", "to", "was", "were", "what", "when", "which", "who", "will", "with", "about",
    "management", "promise", "promised", "promises", "deliver",
}
# fmt: on


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def _format(row: dict) -> str:
    p, v = row["promise"], row["verdict"]
    lines = [
        f"id: {p['id']}",
        f"made: {p['quarter_made']} by {p['speaker']}; due {p['deadline_quarter']}"
        + "".join(f"; repeated {r['quarter']}" for r in p.get("reiterations") or []),
        f"promise: {p['metric']} -> {p['target']}",
        f'quote: "{p["quote"]}"',
    ]
    if v:
        lines.append(f"verdict: {v['status']}; actual: {v['actual'] or 'n/a'}; {v['reasoning']}")
        if v.get("evidence_quote"):
            lines.append(f'evidence: "{v["evidence_quote"]}"')
    else:
        lines.append("verdict: not yet checked")
    return "\n".join(lines)


def relevant_rows(rows: list[dict], question: str, limit: int = MAX_RECORDS) -> list[dict]:
    if len(rows) <= limit:
        return rows
    terms = _terms(question)

    def overlap(row: dict) -> int:
        p = row["promise"]
        return len(terms & _terms(f"{p['metric']} {p['target']} {p['category']} {p['quote']}"))

    return sorted(rows, key=overlap, reverse=True)[:limit]


def ask(store: Store, llm: LLM, symbol: str, question: str) -> AskResult:
    company = store.get_company(symbol)
    if company is None:
        return AskResult(answer=f"SayDo does not track {symbol}.")
    rows = relevant_rows(store.promises_with_verdicts(symbol), question)
    if not rows:
        return AskResult(answer=f"No promises have been extracted for {company.name} yet.")

    prompt = ASK_PROMPT.format(
        name=company.name,
        symbol=symbol,
        question=question.strip()[:1000],
        records="\n\n".join(_format(r) for r in rows),
    )
    result = llm.structured(task="ask", system=ASK_SYSTEM, prompt=prompt, schema=AskResult).data
    known = {r["promise"]["id"] for r in rows}
    result.cited_promise_ids = [i for i in result.cited_promise_ids if i in known]
    return result
