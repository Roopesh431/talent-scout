def to_markdown(b: dict, req: dict) -> str:
    r = b["recommendations"]
    L = [f"# Talent Market Brief: {req['role']} - {req['location']}", "", "## Summary", b["summary"], "",
         "## Insights"]
    L += [f"- **[{i['confidence']}]** {i['finding']} _(n={i['postings_behind']} postings)_" for i in b["insights"]]
    L += ["", "## Recommendations", f"- **Job title:** {r['job_title']}", f"- **Salary band:** {r['salary_band']}",
          f"- **Lead skills:** {', '.join(r['lead_skills'])}", "",
          f"## Hiring outlook: {b['outlook']}", b["outlook_reason"], "", "## Run notes"]
    L += [f"- {n}" for n in b["run_notes"]]
    return "\n".join(L) + "\n"
