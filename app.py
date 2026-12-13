import json
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

from langgraph.types import Command  # noqa: E402
from scout.graph import build  # noqa: E402
from scout.render import to_markdown  # noqa: E402


# MemorySaver keeps graph checkpoints in this Python process.
# This JSON file separately preserves completed report history across app restarts.
HISTORY_DIR = Path(".talent_scout_history")
HISTORY_FILE = HISTORY_DIR / "history.json"


@st.cache_resource
def get_app():
    return build()


def load_history():
    try:
        if HISTORY_FILE.exists():
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        st.sidebar.warning("History file could not be read. Starting with an empty history view.")
    return []


def save_history(items):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    temp = HISTORY_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(HISTORY_FILE)


def upsert_history(record):
    items = load_history()
    for i, old in enumerate(items):
        if old.get("thread_id") == record["thread_id"]:
            items[i] = record
            break
    else:
        items.insert(0, record)
    save_history(items)
    return items


def checkpoint_status(graph, thread_id):
    """Check whether this thread still has a checkpoint in the current process."""
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        return bool(snapshot and snapshot.values)
    except Exception:
        return False


def request_text(values: dict) -> str:
    return (
        f"Role: {values['role']}\n"
        f"Location: {values['location']}, {values['country']}\n"
        f"Seniority: {values['seniority']}\n"
        f"Work arrangement: {values['work_arrangement']}\n"
        f"Currency: {values['currency']}\n"
        f"Look for postings from the last {values['days_old']} days.\n"
        "Treat these as confirmed hiring requirements. Only ask for clarification "
        "if a critical detail remains genuinely ambiguous."
    )


def history_record(thread_id, values, result, status):
    brief = result.get("brief") if result else None
    request = result.get("request") if result else values
    analysis = result.get("analysis") if result else None
    questions = []
    if result and result.get("__interrupt__"):
        questions = result["__interrupt__"][0].value.get("questions", [])
    return {
        "thread_id": thread_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "role": (request or {}).get("role", values.get("role", "Hiring request")),
        "location": (request or {}).get("location", values.get("location", "")),
        "status": status,
        "request": request,
        "brief": brief,
        "analysis": analysis,
        "postings": result.get("postings", []) if result else [],
        "questions": questions,
        "raw_values": values,
    }


def run_agent(graph, values):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    with st.spinner("Planning, fetching and analysing job postings..."):
        result = graph.invoke({"raw_request": request_text(values)}, config)
    status = "Paused — clarification needed" if result.get("__interrupt__") else (
        "Completed" if result.get("brief") else "Needs attention"
    )
    record = history_record(thread_id, values, result, status)
    upsert_history(record)
    st.session_state.active_thread_id = thread_id
    st.session_state.active_result = result
    st.session_state.active_values = values
    st.session_state.selected_history_id = thread_id


def postings_csv(postings):
    import csv
    import io
    buffer = io.StringIO()
    fields = ["id", "title", "company", "location", "created", "min", "max", "salary_period", "url"]
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(postings or [])
    return buffer.getvalue()


def render_evidence(postings, analysis, key_prefix="evidence"):
    postings = postings or []
    st.subheader("Source job postings")
    st.caption(f"{len(postings)} retained relevant postings from the Adzuna search. Listings are the evidence set used by this run.")
    if not postings:
        st.info("This saved report predates source-listing capture, or no postings were retained. Run a new search to generate a browsable evidence set.")
        return

    skills = (analysis or {}).get("skills", [])
    evidence = (analysis or {}).get("skill_evidence", {})
    demand = (analysis or {}).get("demand", {})
    concentration = demand.get("employer_concentration", {})
    if concentration:
        m1, m2, m3 = st.columns(3)
        m1.metric("Unique employers", concentration.get("unique_employers", 0))
        m2.metric("Top employer share", f"{concentration.get('top_employer_share_pct', 0)}%")
        m3.metric("Top 3 employer share", f"{concentration.get('top_three_employer_share_pct', 0)}%")
    if skills:
        with st.expander("Inspect postings behind skill findings", expanded=False):
            skill_names = [x["skill"] for x in skills]
            selected_skill = st.selectbox("Choose a reported skill", skill_names, key=f"{key_prefix}_skill")
            supporting = evidence.get(selected_skill, [])
            st.caption(f"{len(supporting)} supporting postings · reported count: {next((x['postings'] for x in skills if x['skill'] == selected_skill), len(supporting))}")
            for item in supporting[:100]:
                title = item.get("title") or "Untitled posting"
                company = item.get("company") or "Unknown employer"
                location = item.get("location") or "Location not supplied"
                url = item.get("url")
                st.markdown(f"**{title}** · {company}  \n{location}")
                if url:
                    st.markdown(f"[Open original posting]({url})")
                st.divider()
            if len(supporting) > 100:
                st.caption("Showing the first 100 supporting postings to keep the interface responsive.")

    with st.expander("Browse all source postings", expanded=True):
        search = st.text_input("Filter by title, employer or location", key=f"{key_prefix}_filter")
        filtered = [p for p in postings if search.lower() in " ".join(str(p.get(k) or "") for k in ("title", "company", "location")).lower()] if search else postings
        page_size = 20
        pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page = st.selectbox("Page", list(range(1, pages + 1)), key=f"{key_prefix}_page_{search.strip().lower()}")
        start = (int(page) - 1) * page_size
        st.caption(f"Showing {min(start + 1, len(filtered)) if filtered else 0}–{min(start + page_size, len(filtered))} of {len(filtered)} matching postings")
        for item in filtered[start:start + page_size]:
            title = item.get("title") or "Untitled posting"
            company = item.get("company") or "Unknown employer"
            location = item.get("location") or "Location not supplied"
            created = item.get("created") or "Date not supplied"
            salary = "Salary not supplied"
            if item.get("min") is not None or item.get("max") is not None:
                salary = f"{item.get('min', '—')} – {item.get('max', '—')} ({item.get('salary_period') or 'period not specified'})"
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(f"{company} · {location}")
                st.caption(f"Posted: {created} · Salary: {salary}")
                if item.get("url"):
                    st.markdown(f"[View original job posting]({item['url']})")
        st.download_button("Download all source postings (CSV)", postings_csv(postings), "source_job_postings.csv", "text/csv", key=f"{key_prefix}_csv")
        st.download_button("Download evidence dataset (JSON)", json.dumps({"postings": postings, "analysis": analysis or {}}, indent=2), "market_evidence.json", "application/json", key=f"{key_prefix}_json")


COUNTRIES = ["India", "United States", "United Kingdom", "Canada", "Australia", "Germany", "Singapore"]
COUNTRY_CODES = {
    "India": "in", "United States": "us", "United Kingdom": "gb",
    "Canada": "ca", "Australia": "au", "Germany": "de", "Singapore": "sg",
}
SENIORITY = ["Any", "Intern", "Entry-level", "Junior", "Mid-level", "Senior", "Lead", "Director"]
ARRANGEMENTS = ["Any", "On-site", "Hybrid", "Remote"]
CURRENCIES = ["Local currency", "INR", "USD", "GBP", "CAD", "AUD", "EUR", "SGD"]
RECENCY = [7, 14, 30, 60, 90, 180]

graph = get_app()
ss = st.session_state
ss.setdefault("active_thread_id", None)
ss.setdefault("active_result", None)
ss.setdefault("active_values", {})
ss.setdefault("selected_history_id", None)
ss.setdefault("guided_step", 0)
ss.setdefault("guided_values", {})

history = load_history()

# ---------------- Sidebar: persistent report history ----------------
with st.sidebar:
    st.title("🧭 Talent Scout")
    st.caption("Research workspace")
    if st.button("＋ New research", use_container_width=True, type="primary"):
        ss.active_thread_id = None
        ss.active_result = None
        ss.active_values = {}
        ss.selected_history_id = None
        ss.guided_step = 0
        ss.guided_values = {}
        st.rerun()

    st.divider()
    st.subheader("Research history")
    st.caption(f"{len(history)} saved report(s) on this computer")

    if history:
        labels = []
        id_by_label = {}
        for item in history:
            label = f"{item.get('role', 'Untitled')} · {item.get('location', '')} · {item.get('created_at', '')[:16].replace('T', ' ')}"
            labels.append(label)
            id_by_label[label] = item["thread_id"]
        current_label = next(
            (label for label, tid in id_by_label.items() if tid == ss.selected_history_id),
            labels[0],
        )
        chosen = st.selectbox("Open a previous report", labels, index=labels.index(current_label))
        if st.button("Open selected report", use_container_width=True):
            ss.selected_history_id = id_by_label[chosen]
            ss.active_thread_id = id_by_label[chosen]
            ss.active_result = None
            st.rerun()

        if st.button("Clear saved history", use_container_width=True):
            save_history([])
            ss.active_thread_id = None
            ss.active_result = None
            ss.selected_history_id = None
            st.rerun()
    else:
        st.info("No saved reports yet. Completed and paused research sessions will appear here.")

    st.divider()
    st.caption("History is stored locally in `.talent_scout_history/history.json`. Graph checkpoints use MemorySaver and exist only while this app process is running.")

st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market research · LangGraph · Gemini · Adzuna")

# ---------------- Intake ----------------
mode = st.radio(
    "Choose your intake experience",
    ["Quick intake — all details together", "Guided intake — one category at a time"],
    horizontal=True,
    help="Both modes use the same research graph.",
)

if mode.startswith("Quick"):
    st.subheader("Quick intake")
    st.write("Provide the hiring requirements together.")
    with st.form("quick_intake"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Job role *", placeholder="e.g. Data Analyst")
        location = c2.text_input("City / region *", placeholder="e.g. Bengaluru")
        c3, c4 = st.columns(2)
        country = c3.selectbox("Country *", COUNTRIES)
        seniority = c4.selectbox("Seniority", SENIORITY)
        c5, c6, c7 = st.columns(3)
        work_arrangement = c5.selectbox("Work arrangement", ARRANGEMENTS)
        currency = c6.selectbox("Salary currency", CURRENCIES)
        days_old = c7.selectbox("Posting recency (days)", RECENCY, index=2)
        submitted = st.form_submit_button("Start market research", type="primary", use_container_width=True)
    if submitted:
        if not role.strip() or not location.strip():
            st.error("Job role and city/region are required.")
        else:
            values = {
                "role": role.strip(), "location": location.strip(), "country": country,
                "country_code": COUNTRY_CODES[country], "seniority": seniority,
                "work_arrangement": work_arrangement, "currency": currency, "days_old": days_old,
            }
            run_agent(graph, values)
            st.rerun()
else:
    st.subheader("Guided intake")
    steps = [
        ("role", "What role are you hiring for?", "text", "e.g. Backend Engineer"),
        ("location", "Which city or region should we search?", "text", "e.g. Bengaluru"),
        ("country", "Which country is this role based in?", "country", None),
        ("seniority", "What seniority level?", "seniority", None),
        ("work_arrangement", "What is the work arrangement?", "arrangement", None),
        ("currency", "Which salary currency?", "currency", None),
        ("days_old", "How recent should postings be?", "recency", None),
    ]
    step = ss.guided_step
    st.progress(min((step + 1) / len(steps), 1.0), text=f"Category {min(step + 1, len(steps))} of {len(steps)}")
    if step < len(steps):
        key, question, kind, placeholder = steps[step]
        st.markdown(f"**{question}**")
        previous = ss.guided_values.get(key)
        if kind == "text":
            value = st.text_input("Your answer", value=previous or "", placeholder=placeholder, key=f"guided_{key}")
        elif kind == "country":
            value = st.selectbox("Your answer", COUNTRIES, index=COUNTRIES.index(previous) if previous in COUNTRIES else 0, key=f"guided_{key}")
        elif kind == "seniority":
            value = st.selectbox("Your answer", SENIORITY, index=SENIORITY.index(previous) if previous in SENIORITY else 0, key=f"guided_{key}")
        elif kind == "arrangement":
            value = st.selectbox("Your answer", ARRANGEMENTS, index=ARRANGEMENTS.index(previous) if previous in ARRANGEMENTS else 0, key=f"guided_{key}")
        elif kind == "currency":
            value = st.selectbox("Your answer", CURRENCIES, index=CURRENCIES.index(previous) if previous in CURRENCIES else 0, key=f"guided_{key}")
        else:
            value = st.selectbox("Your answer", RECENCY, index=RECENCY.index(previous) if previous in RECENCY else 2, key=f"guided_{key}")
        left, right = st.columns(2)
        if left.button("Back", disabled=step == 0, use_container_width=True):
            ss.guided_values[key] = value
            ss.guided_step -= 1
            st.rerun()
        if right.button("Next", type="primary", use_container_width=True):
            if kind == "text" and not value.strip():
                st.error("This field is required.")
            else:
                ss.guided_values[key] = value.strip() if kind == "text" else value
                ss.guided_step += 1
                st.rerun()
    else:
        values = ss.guided_values
        st.success("Review your hiring requirements")
        st.json(values)
        left, right = st.columns(2)
        if left.button("Start over", use_container_width=True):
            ss.guided_step = 0
            ss.guided_values = {}
            st.rerun()
        if right.button("Start market research", type="primary", use_container_width=True):
            run_agent(graph, {**values, "country_code": COUNTRY_CODES[values["country"]]})
            st.rerun()

# ---------------- Resolve selected history or active graph result ----------------
selected = next((x for x in history if x.get("thread_id") == ss.selected_history_id), None)
active = ss.active_result
active_tid = ss.active_thread_id

# When opening a previous report, first try the live MemorySaver checkpoint.
if selected and (not active or active_tid != selected["thread_id"]):
    active = None
    active_tid = selected["thread_id"]
    ss.active_values = selected.get("raw_values") or {}
    if checkpoint_status(graph, selected["thread_id"]):
        try:
            snapshot = graph.get_state({"configurable": {"thread_id": selected["thread_id"]}})
            if selected.get("status", "").startswith("Paused"):
                active = {"__interrupt__": [{"value": {"questions": selected.get("questions", [])}}]}
            elif snapshot and snapshot.values:
                active = dict(snapshot.values)
        except Exception:
            active = None

# ---------------- Active report / clarification ----------------
if active and active.get("__interrupt__"):
    questions = active["__interrupt__"][0].value.get("questions", [])
    st.warning("The agent is paused and needs clarification.")
    with st.form("agent_clarification"):
        answers = [st.text_input(q, key=f"clarify_{active_tid}_{i}") for i, q in enumerate(questions)]
        submitted_answers = st.form_submit_button("Resume research", type="primary")
    if submitted_answers:
        with st.spinner("Resuming the same LangGraph thread..."):
            resumed = graph.invoke(
                Command(resume=answers),
                {"configurable": {"thread_id": active_tid}},
            )
        status = "Completed" if resumed.get("brief") else (
            "Paused — clarification needed" if resumed.get("__interrupt__") else "Needs attention"
        )
        record = history_record(active_tid, ss.active_values, resumed, status)
        history = upsert_history(record)
        ss.active_result = resumed
        ss.selected_history_id = active_tid
        st.rerun()

elif active and active.get("brief"):
    st.divider()
    st.subheader("Talent market brief")
    request = active.get("request") or (selected or {}).get("request") or {}
    markdown = to_markdown(active["brief"], request)
    st.markdown(markdown)
    c1, c2 = st.columns(2)
    c1.download_button("Download Markdown", markdown, "talent_market_brief.md", use_container_width=True)
    c2.download_button("Download JSON", json.dumps(active["brief"], indent=2), "talent_market_brief.json", use_container_width=True)
    if active.get("analysis"):
        with st.expander("Computed analysis and evidence counts"):
            st.json(active["analysis"])
    render_evidence(active.get("postings", []), active.get("analysis", {}), key_prefix=f"active_{active_tid}")
    st.caption("Source: Adzuna API. Metrics depend on source coverage and available fields.")

elif selected:
    st.divider()
    st.subheader(f"Saved research: {selected.get('role')} · {selected.get('location')}")
    st.caption(f"Saved {selected.get('created_at', '')} · {selected.get('status', 'Saved')}")
    if selected.get("brief"):
        st.markdown(to_markdown(selected["brief"], selected.get("request") or {}))
        c1, c2 = st.columns(2)
        c1.download_button("Download Markdown", to_markdown(selected["brief"], selected.get("request") or {}), "talent_market_brief.md", use_container_width=True)
        c2.download_button("Download JSON", json.dumps(selected["brief"], indent=2), "talent_market_brief.json", use_container_width=True)
        if selected.get("analysis"):
            with st.expander("Saved analysis"):
                st.json(selected["analysis"])
        render_evidence(selected.get("postings", []), selected.get("analysis", {}), key_prefix=f"saved_{selected['thread_id']}")
    elif selected.get("status", "").startswith("Paused"):
        st.warning("This run was paused, but its in-memory checkpoint is no longer available. Start a new run to continue.")
    else:
        st.info("This history entry has no completed report.")

elif active is None:
    st.info("Start a new market research request, or open a previous report from the History panel.")
