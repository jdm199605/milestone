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

def search_openalex(title: str, max_retries=3, sleep_time=1):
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

            article_list = extract_openalex_article_info(get_value_or_default(data, "results", []))

            return article_list
        except Exception as e:
            time.sleep(sleep_time)

    return None


def extract_openalex_article_info(paper_list: List[Dict]):
    """
    Extract article information from OpenAlex API
    Args:
        paper_list: The result from URL of the OpenAlex API endpoint
    Returns:
        A JSON array containing article information
    """

    articles = []

    # Iterate through each result in the API response
    # print([paper_list[0]])
    for result in paper_list:
        article = extract_single_openalex_article_info(result)
        articles.append(article)
    
    if len(articles) > 1:
        final_art = articles[0]
        cite_count = final_art["citation_count"]
        for art in articles[1:]:
            if art["citation_count"] > cite_count:
                final_art = art
                cite_count = art["citation_count"]
        return final_art
    return articles[0]


def extract_single_openalex_article_info(result: Dict):
    """
    Extract article information from OpenAlex API
    Args:
        result: The result from URL of the OpenAlex API endpoint
    Returns:
        A JSON array containing article information
    """
    # from synapse_searcher.paper_retriever.common.paper_util import link_str_list_to_paper_list

    article = {
        "id": get_value_or_default(result, "id", ""),
        "title": get_value_or_default(result, "title", ""),
        "doi": get_value_or_default(result, "doi", ""),
        # "abstract": extract_abstract(result),
        # "authors": extract_authors(result),
        # "reference_work": link_str_list_to_paper_list(extract_references(result)),
        # "related_work": link_str_list_to_paper_list(extract_related_works(result)),
        # "source": extract_source(result),
        "year": "",
        "month": "",
        "day": "",
        "venue": extract_venue(result),
        # "counts_by_year": extract_cite
        "citation_count": get_value_or_default(result, "cited_by_count", 0),
        # "cited_by_api_url": get_value_or_default(result, "cited_by_api_url", "")
    }

    # Process publication date to extract year, month, day
    process_publication_date(article, get_value_or_default(result, "publication_date", ""))

    return article


import math
from typing import Dict, Any, List, Tuple, Optional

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
    
# import json

# # import the function from your module
# # from my_module import single_paper_impact_from_openalex

# # 1. Load the JSON file
# with open("deepdb.json", "r", encoding="utf-8") as f:
#     work = json.load(f)

# # 2. Call the impact function
# result = single_paper_impact_from_openalex(work)

# # 3. Print the results
# print("Impact breakdown for", work.get("title", "Unknown Paper"))
# for k, v in result.items():
#     print(f"{k:20s}: {v}")


# def extract_abstract(result):
#     """
#     Construct abstract by joining all keys from the inverted index
#     Args:
#         result: The article result dictionary from API response
#     Returns:
#         A string where all keys from abstract_inverted_index are joined by spaces
#     """
#     abstract_inverted_index = get_value_or_default(result, "abstract_inverted_index", {})
#     if not abstract_inverted_index:
#         return ""

#     # construct loc to term mapping
#     position_to_term = {}
#     for term, positions in abstract_inverted_index.items():
#         for pos in positions:
#             position_to_term[pos] = term

#     # order by location
#     sorted_positions = sorted(position_to_term.keys())

#     # construct raw text
#     original_text = ' '.join(position_to_term[pos] for pos in sorted_positions)
#     return original_text


# def extract_authors(result):
#     """
#     Extract author information including OpenAlex ID and name
#     Args:
#         result: The article result dictionary from API response
#     Returns:
#         A list of author objects with 'id' and 'name' fields
#     """
#     authors = []
#     for authorship in get_value_or_default(result, "authorships", []):
#         author = {
#             "id": authorship.get("author", {}).get("id", ""),
#             "name": authorship.get("author", {}).get("display_name", "")
#         }
#         authors.append(author)
#     return authors


# def extract_references(result):
#     """
#     Extract OpenAlex IDs of referenced works
#     Args:
#         result: The article result dictionary from API response
#     Returns:
#         A list of OpenAlex IDs for referenced works
#     """
#     return get_value_or_default(result, "referenced_works", [])


# def extract_related_works(result):
#     """
#     Extract OpenAlex IDs of related works
#     Args:
#         result: The article result dictionary from API response
#     Returns:
#         A list of OpenAlex IDs for related works
#     """
#     return get_value_or_default(result, "related_works", [])


def extract_source(result):
    """
    Extract PDF download URL
    Args:
        result: The article result dictionary from API response
    Returns:
        The PDF URL from primary location, or empty string
    """
    primary_location = get_value_or_default(result, "best_oa_location", {})

    return primary_location.get("pdf_url", "")


def process_publication_date(article, publication_date):
    """
    Parse publication date into year, month, day fields
    Args:
        article: The article dictionary to update
        publication_date: The date string in YYYY-MM-DD format
    """
    try:
        if publication_date:
            date_obj = datetime.strptime(publication_date, "%Y-%m-%d")
            article["year"] = date_obj.year
            article["month"] = date_obj.month
            article["day"] = date_obj.day
    except ValueError:
        # Handle invalid date format gracefully
        pass


def extract_venue(result):
    """
    Extract venue information (journal/conference name and ID)
    Args:
        result: The article result dictionary from API response
    Returns:
        A dictionary with venue name and ID
    """
    primary_location = get_value_or_default(result, "primary_location", {})
    source = primary_location.get("source", {})

    if source:
        return {
            "name": source.get("display_name", ""),
            "id": source.get("id", "")
        }
    return {"name": "", "id": ""}


def convert_openalex_url(old_url: str) -> str:
    """
    Convert OpenAlex resource URL from 'openalex.org' to 'api.openalex.org' format

    Args:
        old_url: Original URL in the format 'https://openalex.org/ID'

    Returns:
        Converted URL in the format 'https://api.openalex.org/ID'

    Example:
        >>> convert_openalex_url('https://openalex.org/W102708294')
        'https://api.openalex.org/W102708294'
    """
    # check URL start with 'https://openalex.org/'
    if old_url.startswith('https://openalex.org/'):
        return old_url.replace('https://openalex.org/', 'https://api.openalex.org/')

    # check URL start with 'http://openalex.org/'
    if old_url.startswith('http://openalex.org/'):
        return old_url.replace('http://openalex.org/', 'http://api.openalex.org/')

    return old_url
