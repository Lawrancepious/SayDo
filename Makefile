PY ?= python
COMPANY ?=
company = $(if $(COMPANY),--company $(COMPANY),)

.PHONY: install ingest extract verify score daily app api eval test lint format

install:  ## install SayDo with dev tools
	$(PY) -m pip install -e ".[dev]"

ingest:   ## fetch new transcripts and results (COMPANY=<symbol> for one company)
	$(PY) -m core.cli ingest $(company)

extract:  ## extract promises from new transcripts
	$(PY) -m core.cli extract $(company)

verify:   ## check due promises against later results
	$(PY) -m core.cli verify $(company)

score:    ## recompute credibility scores
	$(PY) -m core.cli score

daily:    ## the full daily job: ingest, extract, verify, score
	$(PY) -m core.cli daily $(company)

app:      ## start the Streamlit app
	$(PY) -m streamlit run ui/app.py

api:      ## start the FastAPI server (docs at http://localhost:8000/docs)
	$(PY) -m uvicorn api.main:app --reload

eval:     ## evaluate against eval/labels and write eval/results.md
	$(PY) -m eval.run

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .
