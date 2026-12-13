# Talent Market Scout Agent

A human-in-the-loop talent-market research agent built with **LangGraph, LangChain, Gemini, Pydantic, Streamlit, and the Adzuna Jobs API**. Given a hiring request, it clarifies ambiguity, plans a search, collects and deduplicates live job postings, analyses demand/compensation/skills, and produces an evidence-backed market brief in JSON and Markdown.

> This is an assessment project, not a commercial labour-market data product. Results depend on the coverage and fields returned by the configured jobs API. Treat estimates as directional, especially for small samples.

## What it does

- Parses a free-text hiring request into typed intake data.
- Pauses for 1–3 clarifying questions when role or location is genuinely ambiguous; resumes on the same LangGraph thread.
- Builds title variants and a location/time-bounded search plan.
- Calls the Adzuna API through a LangChain `@tool`, with bounded retries and partial-result handling.
- Deduplicates and filters postings, then broadens the search at most twice when evidence is sparse.
- Extracts skills in parallel batches with LangGraph `Send`; normalizes common skill aliases and counts each skill once per posting.
- Computes posting volume, recency, employer concentration, salary disclosure and salary distribution in Python.
- Preserves the retained source postings and maps extracted skills back to supporting job records.
- Provides searchable, paginated source listings, original Adzuna links, CSV export and a JSON evidence export.
- Produces Pydantic-validated JSON and readable Markdown, with evidence counts, confidence labels, recommendations and run notes.
- Provides two Streamlit intake experiences: a single form for all hiring details, and a guided one-category-at-a-time wizard.
- Both intake modes feed the same LangGraph research workflow and support agent-generated clarification/resume when needed.
- Provides downloadable JSON/Markdown outputs, plus a CLI for reproducible runs.

## Architecture

```text
START
  |
 intake (typed request via Pydantic)
  |
 route_clarity -- unclear --> clarify [interrupt / resume]
  |                                  |
  +-------------- plan_search <------+ 
                   |
               fetch_postings (LLM tool calling -> Adzuna)
                   |
          route_after_fetch
            |             \
     too few results       enough / retries exhausted
            |                         |
         broaden                       +--> skill_batch (parallel Send)
            |                                      |
            +----> fetch_postings                 stats (deterministic Python)
                                                       |
                                                  write_brief (Pydantic)
                                                       |
                                                      END
```

`State` in `scout/graph.py` carries the request, clarification questions and answers, search plan, postings, retry count, fan-in skill rows, computed analysis, brief and run notes. The graph is compiled with `MemorySaver`; callers must reuse the same `thread_id` when resuming an interrupted run with `Command(resume=...)`.

### Trust boundaries and calculations

The LLM is used for request interpretation, search planning, skill extraction and narrative generation. Numeric market metrics are computed in Python. The brief-writing prompt is explicitly constrained to the computed analysis; the final output is schema-validated with Pydantic. Confidence levels are assigned by deterministic thresholds (`High >= 30`, `Medium >= 10`, otherwise `Low`) using the evidence count attached to each insight.

Salary handling is intentionally conservative: predicted salary records are excluded, and a salary is annualized only when the API response provides a recognized pay period. When period metadata is absent or unsupported, the salary is excluded rather than guessing from its numerical magnitude. Currency conversion is not performed.

## Requirements

- Python 3.10+
- Adzuna API credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`)
- A Gemini API key from Google AI Studio (`GOOGLE_API_KEY`). The default model is `google_genai:gemini-2.5-flash`.

## Setup

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and add your provider and Adzuna credentials. Never commit `.env`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Example `.env`:

```dotenv
GOOGLE_API_KEY=replace_me
ADZUNA_APP_ID=replace_me
ADZUNA_APP_KEY=replace_me
LLM_MODEL=google_genai:gemini-2.5-flash
```

The Gemini integration is provided by `langchain-google-genai`. Keep credentials local and never commit `.env`.

## Run

CLI (asks clarification questions in the terminal when needed):

```bash
python run.py "Data Analyst, Bangalore" --save samples/my-clear-run
python run.py "Engineer, Texas" --save samples/my-ambiguous-run
```

Streamlit:

```bash
streamlit run app.py
```

The UI offers **Quick intake** (all categories in one form) and **Guided intake** (one category per step). Both modes share the same graph, handle agent clarification pauses, display computed analysis, and support JSON/Markdown downloads. Completed runs also expose searchable and paginated source postings, original job links, skill-level evidence, and CSV/JSON evidence exports.

## Tests and quality checks

```bash
python -m py_compile app.py run.py scout/*.py
pytest -q
```

The unit tests cover conservative salary-period handling and the skill-frequency denominator. These tests do not call external APIs or incur LLM costs. Before using the agent for a live market brief, test with real API credentials and inspect the returned posting sample and run notes.

## Sample runs

`samples/clear/` and `samples/ambiguous/` contain example JSON/Markdown briefs and the associated clarification Q&A. Check the run notes and source posting counts before treating any sample metric as current. Re-run the examples with your own API keys to refresh live evidence.

## Known limitations

- Search coverage is limited to the selected jobs API, its supported countries and its available fields.
- Salary values reported by the API are counted separately from salary records that can be annualized. Records with missing/unsupported periods and predicted values are excluded from annualized statistics; no currency conversion is attempted.
- Job descriptions are truncated to control context and cost, which can undercount skills.
- The title relevance filter is token-overlap based and may miss unusual employer wording.
- Skill extraction can fail for an individual batch; the report records failed batches and uses all analysed postings as the percentage denominator to avoid inflating prevalence.
- The graph's `MemorySaver` is in-memory. It supports resuming a session while the process remains alive, but does not provide durable cross-restart persistence.
- The first 400 relevant postings are analysed to bound LLM cost; larger result sets are noted.
- A custom currency request does not trigger foreign-exchange conversion. The report notes this limitation.

## Security

- Store secrets only in `.env` or the hosting platform's secret manager.
- `.env`, virtual environments, caches, and Streamlit secrets are excluded by `.gitignore`.
- Do not upload assessment instructions, credentials, API responses containing personal data, or private customer information to the public repository.

## Project structure

```text
.
├── app.py                   # Streamlit UI
├── run.py                   # CLI runner
├── scout/
│   ├── graph.py             # LangGraph state, nodes, routing, analysis
│   ├── models.py            # Pydantic schemas
│   ├── render.py            # Markdown renderer
│   └── tools.py             # Adzuna LangChain tool
├── samples/                 # Example JSON/Markdown outputs and Q&A
├── tests/                   # Offline unit tests
├── .env.example
└── requirements.txt
```


## Session history and memory

The Streamlit sidebar keeps a local history of completed reports in
`.talent_scout_history/history.json`, so reports remain available after an app
restart on the same machine. This folder is ignored by Git because it contains
generated research output.

The LangGraph graph is compiled with `MemorySaver`. Each run receives a unique
`thread_id`, and clarification resumes with `Command(resume=...)` on that same
thread. `MemorySaver` checkpoints are process-local: they can resume while the
Streamlit Python process remains alive, but they are not durable after a server
restart. The JSON history preserves completed reports, not resumable graph state.
