"""Evaluate SayDo against the hand-labelled set in eval/labels/ and write eval/results.md.

Run with ``make eval`` after ingesting and extracting the labelled transcripts.
"""

import json
import sys
from pathlib import Path

from core.db import Store
from eval.matching import PRF, match

LABELS_DIR = Path(__file__).parent / "labels"
RESULTS_FILE = Path(__file__).parent / "results.md"


def load_labels(directory: Path = LABELS_DIR) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(directory.glob("*.json"))
        if not p.name.startswith("_")
    ]


def evaluate(store: Store, labels: list[dict]) -> tuple[dict[str, str], list[str]]:
    notes: list[str] = []
    extraction = PRF()
    verdict_agree = verdict_total = 0

    for label in labels:
        company, quarter = label["company"], label["quarter"]
        docs = [d for d in store.list_documents(company, "transcript") if d.quarter == quarter]
        if not docs:
            notes.append(f"{company} {quarter}: transcript not ingested; skipped")
            continue
        doc_ids = {d.id for d in docs}
        # Everything SayDo found in this transcript: (quote, promise id). A repeat of an
        # earlier promise counts as found here, and shares the earlier promise's verdict.
        predicted: list[tuple[str, str]] = []
        for p in store.list_promises(company):
            if p.doc_id in doc_ids:
                predicted.append((p.quote, p.id))
            predicted += [(r.quote, p.id) for r in p.reiterations if r.doc_id in doc_ids]
        verdicts = store.verdicts_by_promise(company)
        gold = label["promises"]

        pairs = match([g["quote"] for g in gold], [quote for quote, _ in predicted])
        extraction.add(len(pairs), len(predicted), len(gold))
        for gi, pi in pairs:
            gold_status = gold[gi].get("verdict")
            v = verdicts.get(predicted[pi][1])
            if gold_status and v:
                verdict_total += 1
                verdict_agree += v.status == gold_status

    db = store.db
    kept = db.promises.count_documents({})
    rejected = db.rejected_promises.count_documents({})
    transcripts = db.documents.count_documents({"kind": "transcript", "extracted": True})
    extract_cost = sum(
        c.get("cost_usd", 0) for c in db.llm_calls.find({"task": "extract", "cached": False})
    )

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    metrics = {
        "Companies tracked": str(db.companies.count_documents({})),
        "Transcripts processed": str(transcripts),
        "Promises extracted": str(kept),
        "Promise extraction F1 (vs. hand labels)": (
            f"{extraction.f1:.2f} (P {extraction.precision:.2f}, R {extraction.recall:.2f}; "
            f"{extraction.n_gold} labelled)"
            if extraction.n_gold
            else "no labelled transcripts ingested"
        ),
        "Grounded quotes": (
            f"{pct(kept / (kept + rejected))} ({rejected} rejected)" if kept + rejected else "n/a"
        ),
        "Verifier accuracy (vs. manual review)": (
            f"{pct(verdict_agree / verdict_total)} ({verdict_total} verdicts)"
            if verdict_total
            else "no labelled verdicts to compare"
        ),
        "Avg. cost per transcript (paid-tier equivalent)": (
            f"${extract_cost / transcripts:.4f}" if transcripts else "n/a"
        ),
    }
    return metrics, notes


def render(metrics: dict[str, str], notes: list[str]) -> str:
    lines = ["| Metric | Result |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics.items()]
    if notes:
        lines += ["", "Notes:", *[f"- {n}" for n in notes]]
    return "\n".join(lines) + "\n"


def main() -> int:
    labels = load_labels()
    if not labels:
        print(f"No label files in {LABELS_DIR}. See {LABELS_DIR / 'README.md'}.")
    metrics, notes = evaluate(Store.from_settings(), labels)
    report = render(metrics, notes)
    RESULTS_FILE.write_text(report, encoding="utf-8")
    print(report)
    print(f"Written to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
