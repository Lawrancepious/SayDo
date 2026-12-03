# SayDo

**Do company leaders keep their promises? An agentic AI system that tracks what management says on earnings calls and checks what they actually deliver.**

SayDo reads quarterly earnings-call transcripts of listed Indian companies, extracts every forward-looking promise, and verifies each one against later quarterly results. Each promise is marked **kept**, **missed**, **partially kept** or **pending**, with the exact source quote for both the promise and the evidence. Companies get a **credibility score** that updates as new results come in.

Built with Python, LangGraph and Google Gemini. It runs entirely on free tiers and updates itself every day.

[Live App](#) · [How It Works](#how-it-works) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Run It](#getting-started)

> Replace `#` in the Live App link with your Streamlit Cloud URL once deployed.

---

## Why SayDo

Every quarter, CEOs and CFOs make commitments on earnings calls:

> "We expect EBITDA margins to reach 20% by Q3."
> "Two new plants will be commissioned next fiscal year."
> "We will be net-debt-free by March."

Analysts track these by hand in spreadsheets, if at all. Most investors never find out whether a promise was kept.

SayDo automates the full loop:

1. **Say:** extract every measurable promise from each transcript.
2. **Do:** when the deadline passes, read the actual results and check delivery.
3. **Score:** turn the history into a transparent credibility score for each management team.

Every verdict links to its evidence, so users can check the source instead of trusting the AI.

---

## Features

- **Promise Extractor agent:** Gemini Flash reads the whole transcript in one call (long context, no chunking), with `[Page N]` markers, and returns structured promises: metric, target, deadline, speaker, exact quote and page.
- **Grounding check:** any promise whose quote is not found word for word in the transcript is rejected and logged. Matching ignores PDF artefacts (line breaks, hyphenation, curly quotes) but never the words themselves.
- **Verifier agent:** once a promise's deadline quarter has been reported, it reads that quarter's results and call transcript and decides kept / missed / partially kept. Its evidence quote is grounded too; a verdict whose evidence cannot be found is held as pending.
- **Indian fiscal calendar:** deadlines such as "next fiscal year", "H2 FY26" or "by March" are resolved to April–March fiscal quarters.
- **Credibility score:** a per-company score with a quarter-by-quarter trend line ([formula](#scoring)).
- **Self-updating:** a daily GitHub Actions job discovers new filings on BSE, so the live site stays current.
- **Ask SayDo:** a chat box for questions such as "What did management promise about exports, and did they deliver?", answered only from SayDo's stored records.
- **Cost control:** routes between Gemini Flash and Flash-Lite, escalates only low-confidence verdicts, falls back between models on quota errors, and caches every LLM response in MongoDB, staying inside the free tier.
- **Validated output:** Pydantic schemas validate every LLM response, promise and verdict.

---

## How It Works

```
Q1 call: "Margins will reach 20% by Q3"   ──►  Promise extracted (target: 20%, deadline: Q3 FY26)
                                                        │
Q3 results: reported margin 17.8%         ──►  Verifier: MISSED (17.8% vs 20% target)
                                                        │
                                          ──►  Credibility score updated, both quotes linked
```

---

## Architecture

```mermaid
flowchart LR
    CRON[GitHub Actions<br/>daily cron] --> ING[Ingestion<br/>BSE + companies.yaml]
    ING --> DB[(MongoDB Atlas)]

    subgraph Agents [LangGraph workflow, per company]
        FW[Find work] --> EX[Promise Extractor]
        EX --> GR[Grounding Check]
        GR --> VE[Verifier]
        FW -. nothing new .-> VE
        VE --> SC[Scoring]
    end

    DB --> FW
    SC --> DB
    EX --> LLM[Gemini Flash / Flash-Lite<br/>cached responses]
    VE --> LLM

    API[FastAPI] --> DB
    UI[Streamlit App<br/>leaderboard, timelines, chat] --> DB
    UI --> LLM
```

The Streamlit app reads MongoDB directly, so it deploys as a single service on Streamlit Community Cloud. The FastAPI service exposes the same data for programmatic use.

### Scoring

```
score = 100 × (points + 2 × 0.5) / (resolved promises + 2)
```

Kept = 1 point, partially kept = 0.5, missed = 0; pending promises don't count. The two imaginary half-kept promises keep a short track record near 50: one kept promise scores 67, not 100. The trend line shows the cumulative score by deadline quarter.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Agents & orchestration | LangGraph |
| LLM | Google Gemini API via `google-genai` (Flash, Flash-Lite) |
| API | FastAPI, Pydantic |
| Database | MongoDB Atlas |
| PDF text | pypdf |
| Scheduling | GitHub Actions (cron) |
| UI | Streamlit |
| Testing & CI | pytest, mongomock, Ruff, GitHub Actions |

### Zero-cost setup

| Component | Free service |
|---|---|
| LLM | Gemini API free tier |
| Database | MongoDB Atlas M0 |
| Daily pipeline + CI | GitHub Actions (public repo) |
| Live app | Streamlit Community Cloud |
| Development | GitHub Codespaces (no local RAM needed) |

---

## Data Model

Defined in [`core/schemas.py`](core/schemas.py) (abridged):

```python
class Promise(BaseModel):
    id: str
    company: str
    quarter_made: str          # e.g. "Q1 FY26"
    speaker: str               # e.g. "CFO"
    metric: str                # e.g. "EBITDA margin"
    target: str                # e.g. "20%"
    deadline: str              # as stated, e.g. "by Q3"
    deadline_quarter: str      # normalised, e.g. "Q3 FY26"
    quote: str                 # exact words from the transcript
    source_url: str
    page: int

class Verdict(BaseModel):
    promise_id: str
    status: Literal["kept", "missed", "partially_kept", "pending"]
    actual: str | None         # e.g. "17.8%"
    evidence_quote: str | None
    evidence_url: str | None
    evidence_page: int | None
    reasoning: str
    confidence: float | None
```

---

## Evaluation

Evaluated against a hand-labelled set of promises and verdicts (see [`eval/labels/README.md`](eval/labels/README.md) for the labelling guide).

| Metric | Result |
|---|---|
| Companies tracked | _TBD_ |
| Transcripts processed | _TBD_ |
| Promises extracted | _TBD_ |
| Promise extraction F1 (vs. hand labels) | _TBD_ |
| Grounded quotes | _TBD_ |
| Verifier accuracy (vs. manual review) | _TBD_ |
| Avg. cost per transcript | _TBD_ |

> Fill these in only with numbers measured from your own runs. `make eval` writes them to `eval/results.md`.

---

## Screenshots

| Leaderboard | Company timeline | Ask SayDo |
|---|---|---|
| ![leaderboard](docs/screenshots/leaderboard.png) | ![timeline](docs/screenshots/timeline.png) | ![chat](docs/screenshots/chat.png) |

---

## Project Structure

```
saydo/
├── .devcontainer/          # Codespaces setup
├── .github/workflows/
│   ├── ci.yml              # lint + tests on every push
│   └── daily.yml           # daily ingestion and verification
├── agents/
│   ├── prompts.py          # all LLM prompts in one place
│   ├── extractor.py        # Promise Extractor agent
│   ├── grounding.py        # quote verification
│   ├── verifier.py         # kept / missed / partial decisions
│   ├── scoring.py          # credibility score
│   ├── ask.py              # Ask SayDo question answering
│   └── graph.py            # LangGraph workflow
├── ingest/
│   ├── sources.py          # companies.yaml + BSE announcement discovery
│   ├── http.py             # polite client: robots.txt, rate limits, retries
│   └── pipeline.py         # download, extract text, store
├── core/
│   ├── llm.py              # Gemini client, routing, fallback, caching
│   ├── schemas.py          # Pydantic models
│   ├── db.py               # MongoDB access
│   ├── periods.py          # Indian fiscal quarters
│   ├── pdf.py              # PDF text extraction
│   ├── config.py           # settings from env / .env
│   └── cli.py              # `saydo` command
├── api/main.py             # FastAPI endpoints
├── ui/app.py               # Streamlit app
├── eval/                   # labelled data and evaluation scripts
├── tests/
├── docs/                   # screenshots and diagrams
├── companies.yaml          # companies to track
├── Makefile
└── README.md
```

---

## Getting Started

### Option 1: GitHub Codespaces (recommended)

1. Click **Code → Codespaces → Create codespace on main**.
2. Add secrets in **Settings → Codespaces → Secrets**:
   - `GEMINI_API_KEY` (from [Google AI Studio](https://aistudio.google.com/app/apikey))
   - `MONGODB_URI` (from a free [MongoDB Atlas](https://www.mongodb.com/atlas) M0 cluster)
3. Run:

```bash
make install
make ingest COMPANY=<symbol>   # fetch transcripts and results for one company
make extract                   # extract promises
make verify                    # check promises against later results
make app                       # start the Streamlit app
make eval                      # run the evaluation
```

### Option 2: Local machine

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                # then add your keys
```

Without `make` (e.g. on Windows), use the `saydo` command: `saydo ingest --company TCS`, `saydo extract`, `saydo verify`, `saydo app`, `saydo eval`. `saydo --help` lists everything.

### Option 3: Live app

Open the [Live App](#). It updates daily from the GitHub Actions pipeline.

### Adding companies and documents

Edit [`companies.yaml`](companies.yaml). A `bse_code` turns on automatic discovery of transcripts and results from BSE corporate announcements. Anything discovery misses can be listed by hand under `documents` with a URL or local PDF path.

### Deploying

- **Daily pipeline:** add `GEMINI_API_KEY` and `MONGODB_URI` under **Settings → Secrets and variables → Actions**. The `Daily update` workflow then runs at 08:00 IST, and can be started by hand from the Actions tab.
- **Live app:** on [Streamlit Community Cloud](https://share.streamlit.io), deploy `ui/app.py` from this repo and add the same two keys as app secrets.
- **API:** `make api`, then open http://localhost:8000/docs.

---

## Roadmap

- [ ] **Phase 1:** Ingest transcripts for 5 companies; Promise Extractor agent with Pydantic output and grounding check
- [ ] **Phase 2:** Hand-label 100 promises; measure extraction F1
- [ ] **Phase 3:** Verifier agent against later quarterly results; credibility scoring
- [ ] **Phase 4:** Streamlit leaderboard, company timelines and "Ask SayDo" chat; deploy live
- [ ] **Phase 5:** Daily GitHub Actions pipeline; expand to 20 companies
- [ ] **Stretch:** sector-level comparisons; email alerts when a promise deadline passes; OCR for scanned filings

---

## Data Sources & Responsible Use

- Uses only publicly available earnings-call transcripts and quarterly results published by the companies themselves or by stock exchanges.
- Respects each source's terms of use and `robots.txt`, collects at a slow rate (one request every few seconds per host), and links to the original documents instead of re-hosting them.
- Every verdict is AI-generated and shows its source quotes so users can verify it. Verdicts may be wrong.
- **This project is for research and education only. It is not investment advice.**

---

## Author

**Lawrance Pious A**, AI Engineer
[LinkedIn](https://www.linkedin.com/in/lawrance-pious/) · [GitHub](https://github.com/Lawrancepious)
