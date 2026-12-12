import os
import time
import requests
from langchain_core.tools import tool

BASE = "https://api.adzuna.com/v1/api/jobs"


def _get(url: str, params: dict) -> dict:
    """GET with backoff on 429/5xx/timeouts. Raises after 4 attempts."""
    last = None
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
            else:
                raise ValueError(f"Adzuna HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Adzuna failed after retries: {last}")


def _slim(r: dict) -> dict:
    return {
        "id": str(r.get("id")),
        "title": r.get("title", ""),
        "company": (r.get("company") or {}).get("display_name", "Unknown"),
        "location": (r.get("location") or {}).get("display_name", ""),
        "min": r.get("salary_min"),
        "max": r.get("salary_max"),
        # Adzuna does not consistently expose a salary period. Keep it explicit
        # and unknown rather than guessing hourly/annual from the value magnitude.
        "salary_period": r.get("salary_period") or r.get("salary_type"),
        "predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "desc": (r.get("description") or "")[:600],
        "created": r.get("created"),
        "url": r.get("redirect_url"),
    }


@tool
def search_jobs(what: str, where: str = "", country: str = "us", max_days_old: int = 30, pages: int = 2) -> list[dict]:
    """Search real job postings on Adzuna.
    what: job title keywords (one title variant per call).
    where: city/state/region, empty for country-wide.
    country: 2-letter Adzuna code (us, gb, in, au, ca, de...).
    max_days_old: only postings newer than this many days.
    pages: result pages to fetch (50 postings each, max 5).
    """
    out = []
    for page in range(1, min(pages, 5) + 1):
        params = {
            "app_id": os.environ["ADZUNA_APP_ID"],
            "app_key": os.environ["ADZUNA_APP_KEY"],
            "results_per_page": 50,
            "what": what,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        try:
            data = _get(f"{BASE}/{country}/search/{page}", params)
        except Exception:
            if page == 1:
                raise
            break  # keep partial results
        res = data.get("results", [])
        out += [_slim(x) for x in res]
        if len(res) < 50:
            break
    return out
