import math
from typing import Dict, Any, List, Tuple, Optional
import time
from datetime import datetime
from typing import List, Dict

import requests


def get_value_or_default(data, key, default=None):
    """handle None value"""
    value = None
    try:
        value = data[key]
    except (KeyError, TypeError):
        value = default

    if not value:
        value = default

    return value

def _series_from_counts_by_year(counts_by_year: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    if not counts_by_year:
        return []
    return sorted([(int(r["year"]), int(r["cited_by_count"])) for r in counts_by_year], key=lambda x: x[0])

def _early_window(series: List[Tuple[int,int]], pub_year: Optional[int], months: int) -> int:
    if not series or pub_year is None:
        return 0
    year_to = dict(series)
    if months <= 12:
        return year_to.get(pub_year, 0)
    elif months <= 24:
        return year_to.get(pub_year, 0) + year_to.get(pub_year + 1, 0)
    else:
        win = (months + 11)//12
        return sum(year_to.get(pub_year + i, 0) for i in range(win))

def _recent_two_years_share(series: List[Tuple[int,int]], total: int) -> float:
    if not series or total <= 0:
        return 0.0
    s = series[-2:] if len(series) >= 2 else series[-1:]
    return sum(c for _, c in s) / total

def _soft_sat(x: float, tau: float) -> float:
    """1 - exp(-x/tau), clamps to [0,1]."""
    if tau <= 0:
        tau = 1.0
    y = 1.0 - math.exp(-max(0.0, x) / tau)
    return 0.0 if y < 0 else (1.0 if y > 1.0 else y)

def single_paper_impact_from_openalex(work: Dict[str, Any],
                                      *,
                                      w_total: float = 0.25,
                                      w_vel: float   = 0.25,
                                      w_early: float = 0.25,
                                      w_recent: float= 0.25) -> Dict[str, float]:
    """
    Compute a self-contained impact score using only this paper's citation record.
    Inputs follow the OpenAlex 'work' schema (needs: publication_year, counts_by_year, cited_by_count).
    Returns a dict with components in [0,1] and the final weighted Impact.
    """
    total = int(work.get("cited_by_count", 0))
    pub_year = work.get("publication_year")
    series = _series_from_counts_by_year(work.get("counts_by_year", []))
    years_covered = (series[-1][0] - series[0][0] + 1) if series else 1
    cpy = (total / years_covered) if years_covered > 0 else 0.0

    early_12m = _early_window(series, pub_year, 12)
    early_24m = _early_window(series, pub_year, 24)
    early_24m_share = (early_24m / total) if total > 0 else 0.0
    recent_2y_share = _recent_two_years_share(series, total)

    # Self-derived scales (no field constants)
    tau_vel   = max(1.0, early_24m / 2.0)            # if early uptake big, require higher cpy to saturate
    tau_total = max(10.0, cpy * 5.0)                 # ~5 "paper-years" worth of citations

    S_vel   = _soft_sat(cpy,   tau_vel)
    S_total = _soft_sat(total, tau_total)
    S_early = max(0.0, min(1.0, early_24m_share))
    S_recent= max(0.0, min(1.0, recent_2y_share))

    impact = (w_total*S_total + w_vel*S_vel + w_early*S_early + w_recent*S_recent)
    impact = max(0.0, min(1.0, impact))

    return {
        "total_citations": float(total),
        "years_covered": float(years_covered),
        "citations_per_year": float(cpy),
        "early_12m": float(early_12m),
        "early_24m": float(early_24m),
        "early_24m_share": S_early,          # already [0,1]
        "recent_2y_share": S_recent,         # already [0,1]
        "S_total": S_total,
        "S_vel": S_vel,
        "S_early": S_early,
        "S_recent": S_recent,
        "Impact": impact
    }
    
from src.citation_impact.sem_meta import get_paper_info

def sem_entry(title):
    try:
        c2 = get_paper_info(title)
        score_ = single_paper_impact_from_openalex(c2)
        return score_
    except Exception as e:
        print(e)
        return 0.0
    

def openalex_entry(title: str, max_retries=3, sleep_time=1):
    url = "https://api.openalex.org/works"
    title = title.replace(',', ' ')
    title = title.replace('&', ' ')
    params = {
        "filter": f"title.search:{title}",
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=3)
            if response.status_code != 200:
                # tlogger.error(f"[search_openalex][Attempt {attempt + 1}] Error: HTTP {response.status_code}")
                time.sleep(sleep_time)
                continue

            data = response.json()

            article = extract_openalex_article_info(get_value_or_default(data, "results", []))
            score_ = single_paper_impact_from_openalex(article)
            return score_
        except Exception as e:
            time.sleep(sleep_time)

    return 0.0


def extract_openalex_article_info(paper_list: List[Dict]):
    """
    Extract article information from OpenAlex API
    Args:
        paper_list: The result from URL of the OpenAlex API endpoint
    Returns:
        A JSON array containing article information
    """

    # articles = []

    # Iterate through each result in the API response
    # print([paper_list[0]])
    # for result in paper_list:
    #     article = extract_single_openalex_article_info(result)
    #     articles.append(article)
    
    if len(paper_list) > 1:
        final_art = paper_list[0]
        cite_count = get_value_or_default(final_art, "cited_by_count", 0)
        for art in paper_list[1:]:
            ct = get_value_or_default(art, "cited_by_count", 0)
            if ct > cite_count:
                final_art = art
                cite_count = ct
        return final_art
    return paper_list[0]



