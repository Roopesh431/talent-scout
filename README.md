# Talent Market Scout Agent

LangGraph agent: hiring request -> (optional human clarification) -> real Adzuna postings -> evidence-backed market brief (JSON + Markdown).

## Graph
`intake -> [clarify (interrupt)] -> plan_search -> fetch_postings -> [broaden x<=2] -> skill_batch (Send, parallel) -> stats -> write_brief`

- **Routing 1** (`route_clarity`): questions present -> pause via `interrupt()`; resume with `Command(resume=answers)` on the same `thread_id` (MemorySaver).
- **Routing 2** (`route_after_fetch`): <15 relevant postings and retries < 2 -> `broaden`; else analyse with whatever we have.
- **Tool calling**: `search_jobs` (`@tool`) is bound to the model, which chooses the calls per title variant.
- **Numbers vs LLM**: counts, salary quartiles, recency, employers and skill counts are computed in Python. The LLM only extracts skills per posting and writes prose. Confidence tags are rule-based on postings behind each insight (High >=30, Medium 10-29, Low <10).
- **Structured output**: Pydantic models (`scout/models.py`) with retry.

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add Anthropic + Adzuna (free) keys
python run.py "Data Analyst, Bangalore" --save samples/clear
python run.py "Engineer, Texas" --save samples/ambiguous
```

## Known limitations
- Adzuna descriptions are truncated (~500 chars), so skill counts under-count.
- Adzuna salaries are often predicted; those are excluded, so pay sample can be small.
- No FX conversion; salaries stay in the API's local currency.
- Relevance filter is token-overlap on titles, so it can drop odd title wording.
- Zero postings returns a stub brief with outlook "Hard to fill" and a no-data reason.
- Postings capped at 400 per run (cost).
