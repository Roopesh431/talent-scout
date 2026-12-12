import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
from langgraph.types import Command  # noqa: E402

from scout.graph import build  # noqa: E402
from scout.render import to_markdown  # noqa: E402
import json  # noqa: E402


@st.cache_resource
def get_app():
    return build()  # one MemorySaver shared across reruns


app, ss = get_app(), st.session_state
ss.setdefault("tid", str(uuid.uuid4()))
ss.setdefault("res", None)
cfg = lambda: {"configurable": {"thread_id": ss.tid}}  # noqa: E731

st.title("Talent Market Scout")
c1, c2, c3 = st.columns(3)
role = c1.text_input("Job role", placeholder="Data Analyst")
location = c2.text_input("Location", placeholder="Bangalore")
level = c3.selectbox("Level", ["Any", "Intern", "Junior", "Mid", "Senior", "Lead"])
if st.button("Run", type="primary"):
    if not role.strip() or not location.strip():
        st.warning("Enter both a job role and a location.")
    else:
        req = f"{role.strip()}, {location.strip()}" + ("" if level == "Any" else f" ({level} level)")
        ss.tid = str(uuid.uuid4())
        ss.res = None
        with st.spinner("Planning, fetching postings, analysing..."):
            ss.res = app.invoke({"raw_request": req}, cfg())

res = ss.res
if res and res.get("__interrupt__"):
    qs = res["__interrupt__"][0].value["questions"]
    st.info("I need a bit more info before searching.")
    with st.form("clarify"):
        ans = [st.text_input(q, key=f"a{i}") for i, q in enumerate(qs)]
        if st.form_submit_button("Submit answers"):
            with st.spinner("Resuming..."):
                ss.res = app.invoke(Command(resume=ans), cfg())
            st.rerun()
elif res and "brief" in res:
    md = to_markdown(res["brief"], res["request"])
    st.markdown(md)
    c1, c2 = st.columns(2)
    c1.download_button("Download Markdown", md, "brief.md")
    c2.download_button("Download JSON", json.dumps(res["brief"], indent=2), "brief.json")
    with st.expander("Computed analysis (source of every number)"):
        st.json(res["analysis"])
    st.caption("Data: The Adzuna API (https://www.adzuna.com)")