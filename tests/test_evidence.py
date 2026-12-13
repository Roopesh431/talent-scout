from scout.graph import stats, _location_key


def make_post(i, company="Acme", **extra):
    item = {"id": str(i), "title": "Software Engineer", "company": company,
            "location": "Hyderabad", "min": None, "max": None,
            "salary_period": None, "predicted": False, "desc": "",
            "created": None, "url": f"https://jobs.example/{i}"}
    item.update(extra)
    return item


def state(posts, rows):
    return {"postings": posts, "request": {"country_code": "in", "location": "Hyderabad, India", "role": "Software Engineer"},
            "retries": 0, "plan": {"where": "Hyderabad"}, "skill_rows": rows}


def test_skill_evidence_maps_skill_to_source_postings():
    posts = [make_post(0), make_post(1, company="Beta")]
    result = stats(state(posts, [{"idx": 0, "skills": ["Java"]}, {"idx": 1, "skills": ["Java", "Python"]}]))["analysis"]
    java = result["skill_evidence"]["java"]
    assert len(java) == 2
    assert java[0]["url"] == "https://jobs.example/0"


def test_salary_reported_is_separate_from_annualized():
    posts = [make_post(0, min=20, max=30), make_post(1)]
    comp = stats(state(posts, []))["analysis"]["compensation"]
    assert comp["n_salary_reported"] == 1
    assert comp["n_with_salary"] == 0
    assert comp["n_missing_or_unsupported_period"] == 1


def test_employer_concentration_is_computed():
    posts = [make_post(0, company="A"), make_post(1, company="A"), make_post(2, company="B"), make_post(3, company="C")]
    demand = stats(state(posts, []))["analysis"]["demand"]["employer_concentration"]
    assert demand["unique_employers"] == 3
    assert demand["top_employer_share_pct"] == 50.0
    assert demand["top_three_employer_share_pct"] == 100.0


def test_city_country_suffix_normalizes_for_scope_check():
    assert _location_key("Hyderabad", "in") == _location_key("Hyderabad, India", "in")
