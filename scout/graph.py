import operator
import os
import re
import statistics as st
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated, TypedDict

try:
    from langchain.chat_models import init_chat_model
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send, interrupt
except ImportError as exc:  # allow pure analysis helpers to be tested without app dependencies
    init_chat_model = None
    MemorySaver = None
    StateGraph = None
    Send = None
    interrupt = None
    _DEPENDENCY_ERROR = exc
else:
    _DEPENDENCY_ERROR = None

from .models import (BatchSkills, Brief, Insight, Intake, Recommendations, SearchPlan)
try:
    from .tools import search_jobs
except ImportError as exc:
    search_jobs = None
    if _DEPENDENCY_ERROR is None:
        _DEPENDENCY_ERROR = exc

MIN_POSTINGS = 15   # below this we broaden (max 2 retries)
MAX_RETRIES = 2
BATCH = 50          # postings per skill-extraction LLM call
MAX_ANALYSE = 400   # cost cap
HIGH, MEDIUM = 30, 10  # confidence thresholds on postings_behind

CURRENCY = {"us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD",
            "de": "EUR", "fr": "EUR", "sg": "SGD"}
ALIAS = {"postgres": "postgresql", "js": "javascript", "node": "node.js", "nodejs": "node.js",
         "ml": "machine learning", "k8s": "kubernetes", "powerbi": "power bi",
         "ms excel": "excel", "microsoft excel": "excel", "golang": "go", "sklearn": "scikit-learn",
         "scikit learn": "scikit-learn", "amazon web services": "aws", "gcp": "google cloud",
         "reactjs": "react", "react.js": "react", "py": "python", "tf": "tensorflow"}


# ---------- State ----------
class State(TypedDict, total=False):
    raw_request: str                     # user's free-text request
    request: dict                        # parsed Intake (role, location, country_code, ...)
    questions: list[str]                 # clarifying questions (empty => skip pause)
    qa: list[dict]                       # {q, a} pairs from the human
    plan: dict                           # SearchPlan
    postings: list[dict]                 # deduped, relevant postings
    retries: int                         # broaden attempts used
    skill_rows: Annotated[list, operator.add]   # fan-in from parallel skill_batch nodes
    analysis: dict                       # computed stats
    brief: dict                          # final Brief
    notes: Annotated[list, operator.add]        # run notes / assumptions


@lru_cache
def llm():
    if init_chat_model is None:
        raise RuntimeError("Install requirements.txt before running the agent") from _DEPENDENCY_ERROR
    return init_chat_model(os.getenv("LLM_MODEL", "google_genai:gemini-2.5-flash"), temperature=0)


def structured(schema):
    return llm().with_structured_output(schema).with_retry(stop_after_attempt=3)


# ---------- Nodes ----------
def _parse(text: str) -> Intake:
    sys = ("Parse a hiring request for a job-market analysis. Return role, location, Adzuna country_code, "
           "optional seniority/remote/currency. Ask 1-3 short questions ONLY if genuinely ambiguous: role family "
           "unclear (e.g. 'Engineer'), location missing or ambiguous in scope/country. If clear, return no questions. "
           "Infer country from known places (Bangalore->in, Texas->us).")
    return structured(Intake).invoke([("system", sys), ("user", text)])


def intake(state: State):
    r = _parse(state["raw_request"])
    return {"request": r.model_dump(exclude={"questions"}), "questions": r.questions[:3],
            "retries": 0, "postings": [], "qa": []}


def route_clarity(state: State):
    return "clarify" if state.get("questions") else "plan_search"


def clarify(state: State):
    answers = interrupt({"questions": state["questions"]})  # graph pauses here
    if isinstance(answers, str):
        answers = [answers]
    qa = [{"q": q, "a": a} for q, a in zip(state["questions"], answers)]
    text = (state["raw_request"] + "\nClarifications:\n" + "\n".join(f"Q: {x['q']} A: {x['a']}" for x in qa)
            + "\nMake reasonable assumptions for anything still vague. Return NO questions.")
    r = _parse(text)
    return {"request": r.model_dump(exclude={"questions"}), "qa": qa, "questions": [],
            "notes": [f"Assumed after clarification: role='{r.role}', location='{r.location}', "
                      f"country={r.country_code}, seniority={r.seniority}, remote={r.remote}"]}


def _plan(req: dict, hint: str = "") -> dict:
    sys = ("Create a job search plan: 2-4 realistic job title variants as employers write them, a 'where' string "
           "for the Adzuna API (city/state; empty for country-wide), max_days_old, target posting count. " + hint)
    return structured(SearchPlan).invoke([("system", sys), ("user", str(req))]).model_dump()


def plan_search(state: State):
    return {"plan": _plan(state["request"])}


def broaden(state: State):
    n = state["retries"] + 1
    p = _plan(state["request"], f"This is broadening attempt {n}: the search returned too few postings. "
              "Add synonyms and relax seniority.")
    p["max_days_old"] = {1: 90, 2: 180}[n]
    if n == 2:
        p["where"] = ""  # country-wide
    return {"retries": n, "plan": p,
            "notes": [f"Broadened search (attempt {n}): titles={p['titles']}, where='{p['where'] or 'country-wide'}', "
                      f"days={p['max_days_old']}"]}


STOP = {"senior", "junior", "sr", "jr", "lead", "the", "and", "of", "a", "i", "ii", "iii"}


def _toks(s: str) -> set:
    return set(re.findall(r"[a-z]+", s.lower())) - STOP


def _relevant(title: str, variants: list[str]) -> bool:
    t = _toks(title)
    return any(v and len(v & t) / len(v) >= 0.6 for v in map(_toks, variants))


def fetch_postings(state: State):
    p, r = state["plan"], state["request"]
    notes, new = [], []
    model = llm().bind_tools([search_jobs])  # the model decides how to call the tool
    msg = model.invoke(
        f"Fetch job postings with search_jobs, one call per title variant. Plan: {p}. "
        f"country='{r['country_code']}'. Use pages=2 (or 3 if target is large).")
    calls = msg.tool_calls or [{"args": {"what": t, "where": p["where"], "max_days_old": p["max_days_old"]}}
                               for t in p["titles"]]
    if not msg.tool_calls:
        notes.append("Model made no tool calls; used plan titles directly.")
    for c in calls:
        args = {**c["args"], "country": r["country_code"]}
        args["pages"] = max(int(args.get("pages", 2)), 2)  # models often under-fetch
        try:
            new += search_jobs.invoke(args)
        except Exception as e:
            notes.append(f"Fetch failed for '{args.get('what')}': {e}")
    seen, out = set(), []
    for x in state.get("postings", []) + new:
        key = (x["title"].lower(), x["company"].lower(), x["location"].lower())
        if x["id"] in seen or key in seen:
            continue
        seen.update({x["id"], key})
        out.append(x)
    variants = p["titles"] + [r["role"]]
    rel = [x for x in out if _relevant(x["title"], variants)]
    notes.append(f"Fetched {len(new)} raw, {len(out)} unique, {len(rel)} relevant postings.")
    return {"postings": rel, "notes": notes}


def route_after_fetch(state: State):
    n = len(state["postings"])
    if n < MIN_POSTINGS and state["retries"] < MAX_RETRIES:
        return "broaden"
    if n == 0:
        return "stats"
    posts = state["postings"][:MAX_ANALYSE]
    return [Send("skill_batch", {"batch": posts[i:i + BATCH], "offset": i}) for i in range(0, len(posts), BATCH)]


def skill_batch(s: dict):
    batch, off = s["batch"], s["offset"]
    text = "\n".join(f"[{off + i}] {p['title']} | {p['desc']}" for i, p in enumerate(batch))
    sys = ("For each posting extract concrete skills/tools/technologies (not soft skills). Use canonical short names "
           "(e.g. 'PostgreSQL' not 'Postgres'). Return idx exactly as shown.")
    try:
        out = structured(BatchSkills).invoke([("system", sys), ("user", text)])
        return {"skill_rows": [r.model_dump() for r in out.rows]}
    except Exception as e:
        return {"notes": [f"Skill extraction failed for batch at {off}: {e}"]}


def _canon(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    return ALIAS.get(s, s)


def _location_key(value: str, country_code: str = "") -> str:
    """Normalize common city/country suffixes for scope comparisons, not geocoding."""
    text = re.sub(r"\s+", " ", (value or "").strip().lower())
    text = re.sub(r"[,\s]+", " ", text)
    country_names = {
        "in": {"india"}, "us": {"usa", "united states", "united states of america"},
        "gb": {"uk", "united kingdom", "great britain"}, "ca": {"canada"},
        "au": {"australia"}, "de": {"germany"}, "fr": {"france"}, "sg": {"singapore"},
    }
    words = text.split()
    if country_code and words and " ".join(words[-2:]) in country_names.get(country_code, set()):
        words = words[:-2]
    elif country_code and words and words[-1] in country_names.get(country_code, set()):
        words = words[:-1]
    return " ".join(words)


def stats(state: State):
    posts, req = state["postings"], state["request"]
    n = len(posts)
    cur = req.get("currency") or CURRENCY.get(req["country_code"], "USD")
    notes = []
    now = datetime.now(timezone.utc)
    ages = []
    for p in posts:
        try:
            ages.append((now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days)
        except Exception:
            pass
    # Adzuna salary_min/max do not reliably identify their own pay period.
    # Never infer hourly vs annual from magnitude: that creates false salary bands.
    # Only aggregate salaries when the API payload explicitly provides a period.
    sal = []
    salary_periods = Counter()
    salary_reported = 0
    salary_missing_period = 0
    salary_predicted = 0
    for p in posts:
        lo, hi = p.get("min"), p.get("max")
        has_salary = lo is not None or hi is not None
        if not has_salary:
            continue
        if p.get("predicted"):
            salary_predicted += 1
            continue
        salary_reported += 1
        period = (p.get("salary_period") or "").strip().lower()
        if lo is None or hi is None or not period:
            salary_missing_period += 1
            continue
        mid = (float(lo) + float(hi)) / 2
        if period in {"hour", "hourly"}:
            mid *= 2080
        elif period in {"day", "daily"}:
            mid *= 260
        elif period in {"week", "weekly"}:
            mid *= 52
        elif period in {"month", "monthly"}:
            mid *= 12
        elif period not in {"year", "yearly", "annual", "annually"}:
            salary_missing_period += 1
            continue
        sal.append(mid)
        salary_periods[period] += 1
    comp = {"currency": cur, "period": "annual", "n_salary_reported": salary_reported,
            "salary_reported_pct": round(100 * salary_reported / n, 1) if n else 0,
            "n_with_salary": len(sal), "n_missing_or_unsupported_period": salary_missing_period,
            "n_predicted_excluded": salary_predicted,
            "annualized_salary_pct": round(100 * len(sal) / n, 1) if n else 0,
            "disclosure_pct": round(100 * salary_reported / n, 1) if n else 0,
            "median": round(st.median(sal)) if sal else None,
            "p25": round(st.quantiles(sal, n=4, method="inclusive")[0]) if len(sal) >= 2 else None,
            "p75": round(st.quantiles(sal, n=4, method="inclusive")[2]) if len(sal) >= 2 else None}
    if req.get("currency") and req["currency"] != CURRENCY.get(req["country_code"], req["currency"]):
        notes.append(f"Requested currency {req['currency']} but API returns local currency; no FX conversion done.")
    if salary_reported and salary_missing_period:
        notes.append(f"Salary values were present in {salary_reported} postings; {salary_missing_period} could not be annualized because the pay period or range was missing/unsupported.")
    elif salary_reported == 0:
        notes.append("No salary values were supplied by the source for these postings.")
    rows = {r["idx"]: r["skills"] for r in state.get("skill_rows", [])}
    # The percentage denominator is all postings analysed, not only successful batches.
    # This avoids inflating skill prevalence when a batch extraction fails.
    skill_denominator = min(n, MAX_ANALYSE)
    cnt = Counter(s for sk in rows.values() for s in {_canon(x) for x in sk if x.strip()})
    skills = [{"skill": k, "postings": v,
               "pct": round(100 * v / skill_denominator, 1) if skill_denominator else 0}
              for k, v in cnt.most_common(15)]
    skill_evidence = {}
    for idx, extracted in rows.items():
        if not isinstance(idx, int) or idx < 0 or idx >= len(posts):
            continue
        post = posts[idx]
        for raw_skill in set(_canon(x) for x in extracted if isinstance(x, str) and x.strip()):
            skill_evidence.setdefault(raw_skill, []).append({
                "id": post.get("id"), "title": post.get("title"),
                "company": post.get("company"), "location": post.get("location"),
                "created": post.get("created"), "url": post.get("url"),
            })
    employer_counts = Counter((p.get("company") or "Unknown").strip() or "Unknown" for p in posts)
    top_employers = employer_counts.most_common(10)
    top_employer_share = round(100 * top_employers[0][1] / n, 1) if n else 0
    top_three_share = round(100 * sum(v for _, v in top_employers[:3]) / n, 1) if n else 0
    employer_metrics = {
        "unique_employers": len(employer_counts),
        "top_employers": top_employers,
        "top_employer_share_pct": top_employer_share,
        "top_three_employer_share_pct": top_three_share,
    }
    if n < MIN_POSTINGS:
        notes.append(f"Only {n} relevant postings after {state['retries']} broadening attempts; evidence is thin.")
    if n > MAX_ANALYSE:
        notes.append(f"{n} postings found; analysed first {MAX_ANALYSE} (cost cap).")
    where = state["plan"]["where"]
    scope = where or f"country-wide ({req['country_code']})"
    same_location = bool(where) and _location_key(where, req.get("country_code", "")) == _location_key(req["location"], req.get("country_code", ""))
    if not same_location:
        notes.append(f"Search scope was '{scope}', which may differ from requested location '{req['location']}'.")
    analysis = {"search_scope": scope, "requested_location": req["location"], "location_scope_matches": same_location,
                "n_postings": n, "n_skill_analysed": len(rows), "n_salary_annualized": len(sal),
                "demand": {"median_age_days": st.median(ages) if ages else None,
                           "pct_within_14d": round(100 * sum(a <= 14 for a in ages) / len(ages), 1) if ages else None,
                           "top_employers": top_employers[:5], "employer_concentration": employer_metrics},
                "compensation": comp, "skills": skills, "skill_evidence": skill_evidence}
    return {"analysis": analysis, "notes": notes}


def _tag(n: int) -> str:
    return "High" if n >= HIGH else "Medium" if n >= MEDIUM else "Low"


def write_brief(state: State):
    a, req = state["analysis"], state["request"]
    n = a["n_postings"]
    if n == 0:
        b = Brief(summary=f"No postings could be retrieved for {req['role']} in {req['location']}; no market claims made.",
                  insights=[], recommendations=Recommendations(job_title=req["role"], salary_band="No pay data",
                                                               lead_skills=[]),
                  outlook="Hard to fill", outlook_reason="No postings found - treat as unverified/niche.")
    else:
        sys = ("Write a talent market brief for a client. Use ONLY numbers in the JSON; never invent figures. "
               "3-5 insights; set postings_behind to the count supporting each (salary -> compensation.n_with_salary, "
               "skill -> that skill's postings, demand -> n_postings). salary_band from p25-p75 with currency "
               "(say 'insufficient pay data' if n_with_salary < 5). lead_skills = top 5-8 skills. Outlook from volume, "
               "employer concentration, recency and skill breadth. Low pay disclosure is a data-quality caveat, NOT a hiring-"
               "difficulty signal. Distinguish source salary values from usable annualized salary records; never say "
               "zero employers disclosed pay if raw salary values existed but periods were missing. Use employer "
               "concentration metrics when discussing competition, and do not claim concentration is significant "
               "without evidence. If location_scope_matches is false, state the scope difference. Flag small samples.")
        b = structured(Brief).invoke([("system", sys), ("user", f"Request: {req}\nAnalysis: {a}")])
    for i in b.insights:  # confidence is rule-based, not LLM-chosen
        i.postings_behind = min(i.postings_behind, n)
        i.confidence = _tag(i.postings_behind)
    notes = [f"Q: {x['q']} | A: {x['a']}" for x in state.get("qa", [])]
    notes += [f"Postings analysed: {n} ({a['n_skill_analysed']} with skills extracted)",
              f"Employer-reported salary values present in {a['compensation']['n_salary_reported']} postings "
              f"({a['compensation']['salary_reported_pct']}%); {a['compensation']['n_with_salary']} could be annualized; "
              f"{a['compensation']['n_missing_or_unsupported_period']} had missing/unsupported periods; "
              f"{a['compensation']['n_predicted_excluded']} predicted records excluded"]
    b.run_notes = notes + state.get("notes", [])
    return {"brief": b.model_dump()}


def build():
    if StateGraph is None:
        raise RuntimeError("Install requirements.txt before running the agent") from _DEPENDENCY_ERROR
    g = StateGraph(State)
    for name, fn in [("intake", intake), ("clarify", clarify), ("plan_search", plan_search),
                     ("fetch_postings", fetch_postings), ("broaden", broaden), ("skill_batch", skill_batch),
                     ("stats", stats), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_clarity, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "plan_search")
    g.add_edge("plan_search", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch)  # "broaden" | "stats" | [Send...]
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("skill_batch", "stats")
    g.add_edge("stats", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver())