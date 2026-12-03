# Hand labels

One JSON file per transcript, named `<SYMBOL>_<QUARTER>.json` (e.g. `ABC_Q1FY26.json`).
Copy [`_template.json`](_template.json) to start. Files starting with `_` are ignored.

```json
{
  "company": "ABC",
  "quarter": "Q1 FY26",
  "source_url": "https://... (the transcript PDF)",
  "labeller": "your initials",
  "promises": [
    {
      "quote": "exact words from the transcript",
      "metric": "EBITDA margin",
      "target": "20%",
      "deadline": "Q3 FY26",
      "verdict": "missed"
    }
  ]
}
```

`company` and `quarter` must match the transcript as ingested (the same symbol as in
`companies.yaml`, and the quarter the call reports on). `verdict` is optional; add it
once you have checked the later results yourself (`kept`, `missed`, `partially_kept`
or `pending`).

## What counts as a promise

Label a statement when it is **said by management**, is **about the future**, and can be
**checked from later results**: a number with a period (margin, revenue growth, capex,
debt, capacity, volume) or a dated event (plant commissioned, product launched,
net-debt-free).

Do not label: vague optimism ("we remain confident"), comments on past results, analyst
questions, or the safe-harbour disclaimer. If one commitment is repeated, label it once.

## Workflow

1. Add the transcript to `companies.yaml` and run `make ingest COMPANY=<symbol>`.
2. Label it by reading the PDF yourself, **before** looking at SayDo's output.
3. Run `make extract`, `make verify`, then `make eval`.

Aim for about 100 promises across at least 5 companies before quoting F1 numbers.
