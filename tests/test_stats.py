from scout.graph import stats


def base_state(postings, skill_rows=None):
    return {
        "postings": postings,
        "request": {"country_code": "in", "location": "Bangalore", "role": "Data Analyst"},
        "retries": 0,
        "plan": {"where": "Bangalore"},
        "skill_rows": skill_rows or [],
    }


def posting(**kwargs):
    p = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore",
         "min": None, "max": None, "predicted": False, "desc": "", "created": None}
    p.update(kwargs)
    return p


def test_salary_period_is_not_guessed_from_magnitude():
    result = stats(base_state([posting(min=20, max=30)]))["analysis"]["compensation"]
    assert result["n_with_salary"] == 0
    assert result["median"] is None


def test_hourly_salary_is_annualized_only_with_explicit_period():
    result = stats(base_state([posting(min=20, max=30, salary_period="hourly")]))["analysis"]["compensation"]
    assert result["n_with_salary"] == 1
    assert result["median"] == 52000


def test_skill_percentage_uses_all_analysed_postings_as_denominator():
    posts = [posting(id=str(i)) for i in range(4)]
    rows = [{"idx": 0, "skills": ["Python"]}, {"idx": 1, "skills": ["Python"]}]
    skills = stats(base_state(posts, rows))["analysis"]["skills"]
    python = next(x for x in skills if x["skill"] == "python")
    assert python["postings"] == 2
    assert python["pct"] == 50.0
