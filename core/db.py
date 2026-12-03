"""MongoDB access. Every read and write the app makes goes through ``Store``."""

from datetime import timedelta
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database

from core.config import Settings, get_settings
from core.periods import Quarter, parse_quarter
from core.schemas import (
    Company,
    CompanyScore,
    Document,
    Promise,
    Reiteration,
    Verdict,
    utcnow,
)


def _dump(model) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _qkey(text: str) -> Quarter:
    return parse_quarter(text) or Quarter(0, 1)


def _strip(doc: dict | None) -> dict | None:
    if doc is not None:
        doc.pop("_id", None)
    return doc


class Store:
    def __init__(self, db: Database):
        self.db = db
        self._ensure_indexes()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "Store":
        settings = settings or get_settings()
        client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000, tz_aware=True)
        return cls(client[settings.mongodb_db])

    def _ensure_indexes(self) -> None:
        self.db.documents.create_index([("company", ASCENDING), ("kind", ASCENDING)])
        self.db.documents.create_index("source_url", unique=True)
        self.db.promises.create_index("company")
        self.db.verdicts.create_index("company")
        self.db.llm_calls.create_index("doc_id")

    # ------------------------------------------------------------------ companies
    def upsert_company(self, company: Company) -> None:
        self.db.companies.update_one({"_id": company.symbol}, {"$set": _dump(company)}, upsert=True)

    def get_company(self, symbol: str) -> Company | None:
        doc = _strip(self.db.companies.find_one({"_id": symbol}))
        return Company(**doc) if doc else None

    def list_companies(self) -> list[Company]:
        return [Company(**_strip(d)) for d in self.db.companies.find().sort("symbol")]

    # ------------------------------------------------------------------ documents
    def has_document_url(self, url: str) -> bool:
        return self.db.documents.count_documents({"source_url": url}, limit=1) > 0

    def upsert_document(self, doc: Document) -> None:
        self.db.documents.update_one({"_id": doc.id}, {"$set": _dump(doc)}, upsert=True)

    def get_document(self, doc_id: str) -> Document | None:
        doc = _strip(self.db.documents.find_one({"_id": doc_id}))
        return Document(**doc) if doc else None

    def list_documents(self, company: str, kind: str | None = None) -> list[Document]:
        query: dict[str, Any] = {"company": company}
        if kind:
            query["kind"] = kind
        docs = [Document(**_strip(d)) for d in self.db.documents.find(query)]
        return sorted(docs, key=lambda d: (_qkey(d.quarter), d.kind))

    def transcripts_to_extract(self, company: str) -> list[Document]:
        """Unprocessed transcripts, oldest first, so repeats link back to the original promise."""
        query = {"company": company, "kind": "transcript", "extracted": False}
        docs = [Document(**_strip(d)) for d in self.db.documents.find(query)]
        return sorted(docs, key=lambda d: _qkey(d.quarter))

    def mark_extracted(self, doc_id: str) -> None:
        self.db.documents.update_one({"_id": doc_id}, {"$set": {"extracted": True}})

    # ------------------------------------------------------------------ promises
    def add_promise(self, promise: Promise) -> bool:
        """Insert a promise if it is new. Returns True when it was inserted."""
        result = self.db.promises.update_one(
            {"_id": promise.id}, {"$setOnInsert": _dump(promise)}, upsert=True
        )
        return result.upserted_id is not None

    def list_promises(self, company: str) -> list[Promise]:
        return [Promise(**_strip(d)) for d in self.db.promises.find({"company": company})]

    def open_promises(self, company: str, as_of: str) -> list[Promise]:
        """Promises made before quarter ``as_of`` whose deadline had not yet passed then."""
        now = _qkey(as_of)
        return [
            p
            for p in self.list_promises(company)
            if _qkey(p.quarter_made) < now <= _qkey(p.deadline_quarter)
        ]

    def add_reiteration(self, promise_id: str, reiteration: Reiteration) -> bool:
        """Record that a later call repeated a promise (once per call). True if recorded."""
        result = self.db.promises.update_one(
            {"_id": promise_id, "reiterations.doc_id": {"$ne": reiteration.doc_id}},
            {"$push": {"reiterations": _dump(reiteration)}},
        )
        return result.modified_count > 0

    def log_rejected(self, company: str, doc_id: str, candidate: dict, reason: str) -> None:
        self.db.rejected_promises.insert_one(
            {"company": company, "doc_id": doc_id, "candidate": candidate, "reason": reason,
             "at": utcnow()}
        )  # fmt: skip

    # ------------------------------------------------------------------ verdicts
    def save_verdict(self, verdict: Verdict) -> None:
        self.db.verdicts.update_one(
            {"_id": verdict.promise_id}, {"$set": _dump(verdict)}, upsert=True
        )

    def verdicts_by_promise(self, company: str) -> dict[str, Verdict]:
        return {
            d["promise_id"]: Verdict(**_strip(d))
            for d in self.db.verdicts.find({"company": company})
        }

    # ------------------------------------------------------------------ scores
    def save_score(self, score: CompanyScore) -> None:
        self.db.scores.update_one({"_id": score.company}, {"$set": _dump(score)}, upsert=True)

    def get_score(self, company: str) -> CompanyScore | None:
        doc = _strip(self.db.scores.find_one({"_id": company}))
        return CompanyScore(**doc) if doc else None

    def leaderboard(self) -> list[dict[str, Any]]:
        names = {c.symbol: c for c in self.list_companies()}
        rows = []
        for doc in self.db.scores.find().sort("score", DESCENDING):
            score = CompanyScore(**_strip(doc))
            company = names.get(score.company)
            rows.append(
                {
                    "symbol": score.company,
                    "name": company.name if company else score.company,
                    "sector": company.sector if company else None,
                    **score.model_dump(mode="json", exclude={"company", "trend"}),
                }
            )
        # Companies with no resolved promises yet go last.
        return sorted(rows, key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    def promises_with_verdicts(self, company: str) -> list[dict[str, Any]]:
        verdicts = self.verdicts_by_promise(company)
        rows = []
        for p in self.list_promises(company):
            v = verdicts.get(p.id)
            rows.append({"promise": _dump(p), "verdict": _dump(v) if v else None})
        return sorted(
            rows,
            key=lambda r: (_qkey(r["promise"]["quarter_made"]), r["promise"]["page"]),
            reverse=True,
        )

    # ------------------------------------------------------------------ LLM cache and usage
    def cache_get(self, key: str) -> str | None:
        doc = self.db.llm_cache.find_one({"_id": key})
        return doc["response"] if doc else None

    def cache_set(self, key: str, response: str, model: str) -> None:
        self.db.llm_cache.update_one(
            {"_id": key},
            {"$set": {"response": response, "model": model, "at": utcnow()}},
            upsert=True,
        )

    def log_llm_call(self, **fields: Any) -> None:
        self.db.llm_calls.insert_one({**fields, "at": utcnow()})

    def recent_llm_calls(self, days: int = 1) -> int:
        since = utcnow() - timedelta(days=days)
        return self.db.llm_calls.count_documents({"at": {"$gte": since}, "cached": False})
