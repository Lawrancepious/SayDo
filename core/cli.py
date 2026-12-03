"""Command-line entry point: ``saydo <command>`` (or ``python -m core.cli <command>``)."""

import argparse
import logging
import subprocess
import sys
from datetime import date

from core.config import get_settings


def _store():
    from core.db import Store

    return Store.from_settings()


def _companies(symbol: str | None):
    from ingest.sources import load_companies

    configs = load_companies(get_settings().companies_file)
    if symbol:
        configs = [c for c in configs if c.company.symbol == symbol.upper()]
        if not configs:
            sys.exit(f"{symbol} is not in {get_settings().companies_file}")
    return configs


def cmd_ingest(args) -> None:
    from ingest.http import PoliteClient
    from ingest.pipeline import ingest_company

    store = _store()
    since = date.fromisoformat(args.since) if args.since else None
    with PoliteClient() as client:
        for config in _companies(args.company):
            added = ingest_company(store, config, client, since)
            print(f"{config.company.symbol}: {len(added)} new documents")


def _run(args, steps) -> int:
    from agents.graph import run_company
    from core.llm import GeminiLLM

    store = _store()
    llm = GeminiLLM(store=store)
    symbols = (
        [c.company.symbol for c in _companies(args.company)]
        if args.company
        else [c.symbol for c in store.list_companies()]
    )
    failures = 0
    for symbol in symbols:
        state = run_company(store, llm, symbol, steps)
        print(
            f"{symbol}: +{state.get('promises_added', 0)} promises, "
            f"{state.get('promises_repeated', 0)} repeats of earlier ones, "
            f"{state.get('promises_rejected', 0)} rejected by grounding; "
            f"{state.get('verdicts_written', 0)} verdicts, score {state.get('score')}"
        )
        for err in state.get("errors", []):
            print(f"  error: {err}", file=sys.stderr)
        failures += bool(state.get("errors"))
    return 1 if failures else 0


def cmd_extract(args) -> int:
    return _run(args, ["extract"])


def cmd_verify(args) -> int:
    return _run(args, ["verify"])


def cmd_daily(args) -> int:
    cmd_ingest(args)
    return _run(args, ["extract", "verify"])


def cmd_score(args) -> None:
    from agents.scoring import score_company

    store = _store()
    for company in store.list_companies():
        s = score_company(
            company.symbol, store.list_promises(company.symbol),
            store.verdicts_by_promise(company.symbol),
        )  # fmt: skip
        store.save_score(s)
        print(f"{company.symbol}: {s.score}")


def cmd_app(args) -> int:
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "ui/app.py"])


def cmd_api(args) -> int:
    return subprocess.call([sys.executable, "-m", "uvicorn", "api.main:app", "--reload"])


def cmd_eval(args) -> int:
    sys.path.insert(0, ".")  # eval/ lives in the repo, not in the installed package
    from eval.run import main as run_eval

    return run_eval()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="saydo", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, help_, company=True, since=False):
        p = sub.add_parser(name, help=help_)
        if company:
            p.add_argument("--company", help="limit to one company symbol")
        if since:
            p.add_argument("--since", help="look for filings since YYYY-MM-DD")
        p.set_defaults(fn=fn)

    add("ingest", cmd_ingest, "fetch new transcripts and results", since=True)
    add("extract", cmd_extract, "extract promises from new transcripts")
    add("verify", cmd_verify, "check due promises against later results")
    add("daily", cmd_daily, "ingest, extract, verify and score (the daily job)", since=True)
    add("score", cmd_score, "recompute credibility scores", company=False)
    add("app", cmd_app, "start the Streamlit app", company=False)
    add("api", cmd_api, "start the FastAPI server", company=False)
    add("eval", cmd_eval, "evaluate against the hand-labelled set", company=False)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "pymongo", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
