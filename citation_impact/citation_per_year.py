import os
import requests
from collections import Counter
from time import sleep
import time

BASE = "https://api.semanticscholar.org/graph/v1"
HEADERS = {"User-Agent": "s2-yearly-cites/1.0"}
# if (key := os.getenv("S2_API_KEY")):
HEADERS["x-api-key"] = 'ZjHfe1tvmR9k3CNPIk79i7LdmFiUyopfvydPAIhg'

def safe_get(url, params, headers, tries=5, backoff=1.0, timeout=30):
    """
    GET with retries on 429 and 5xx errors.
    Exponential backoff: wait backoff * (2^attempt) seconds.
    """
    last_exc = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 429 or 500 <= r.status_code < 600:
                # rate limit or server error -> backoff
                wait = backoff * (2 ** i)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last_exc = e
            wait = backoff * (2 ** i)
            time.sleep(wait)
    # If we exhaust retries, raise the last exception
    raise RuntimeError(f"GET failed after {tries} attempts: {last_exc}")

def get_citations_by_year(paper_id: str, limit: int = 1000) -> Counter:
    """
    Returns a Counter mapping year -> number of citing papers published that year.
    """
    counts = Counter()
    offset = 0

    while True:
        params = {
            "fields": "citingPaper.year",
            "limit": limit,
            "offset": offset
        }
        url = f"{BASE}/paper/{paper_id}/citations"
        # resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        resp = safe_get(url, params=params, headers=HEADERS, timeout=30)
        # resp.raise_for_status()
        data = resp.json()
        items = data.get("data", [])
        if not items:
            break
        for rec in items:
            citing = rec.get("citingPaper", {})
            year = citing.get("year")
            if year is not None:
                counts[year] += 1
        # stop if fewer than limit, i.e. last page
        if len(items) < limit:
            break
        offset += limit
        # optional: rate-limit safe pause
        sleep(0.1)

    return counts

# if __name__ == "__main__":
#     pid = "DOI:10.1145/3292500.3330651"  # or paperId
#     c = get_citations_by_year(pid)
#     # print sorted by year
#     for year in sorted(c):
#         print(year, c[year])