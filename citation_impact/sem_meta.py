#!/usr/bin/env python3
"""
Fetch paper metadata from Semantic Scholar by title.

Usage:
  python s2_by_title.py "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting"

Optional:
  export S2_API_KEY="your_api_key_here"
"""

from __future__ import annotations
import os
import sys
import json
import time
import urllib.parse
import difflib
import requests
from typing import Any, Dict, List, Optional
from src.citation_impact.citation_per_year import get_citations_by_year

S2_BASE = "https://api.semanticscholar.org/graph/v1"
# choose the fields you want; add/remove as needed
S2_FIELDS = ",".join([
    "title",
    "abstract",
    "year",
    "publicationDate",
    "venue",
    # "publicationTypes",
    # "journal",
    "externalIds",
    # "url",
    "openAccessPdf",
    # "doi",
    # "fieldsOfStudy",
    "citationCount",
    "referenceCount",
    "authors.name",
    # "authors.authorId",
    # "citingPaper.year"
    # "citationCountByYear"
])

def _headers() -> Dict[str, str]:
    headers = {"User-Agent": "s2-by-title/1.0"}
    api_key = 'ZjHfe1tvmR9k3CNPIk79i7LdmFiUyopfvydPAIhg' #os.getenv("S2_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key  # Semantic Scholar expects this exact header
    return headers

def _get(url: str, params: Dict[str, Any], tries: int = 3, backoff: float = 1.0) -> requests.Response:
    last_exc = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=_headers(), timeout=20)
            if r.status_code == 429:
                # rate-limited: exponential backoff
                time.sleep(backoff * (2 ** i))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last_exc = e
            time.sleep(backoff * (2 ** i))
    raise RuntimeError(f"Failed to GET {url} after {tries} tries: {last_exc}")

def _normalize_title(t: Optional[str]) -> str:
    return (t or "").strip().lower()

def _best_title_match(query_title: str, candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Pick the candidate whose title is closest to the query title using a simple ratio."""
    if not candidates:
        return None
    qt = _normalize_title(query_title)
    best = None
    best_score = -1.0
    for c in candidates:
        ct = _normalize_title(c.get("title"))
        score = difflib.SequenceMatcher(None, qt, ct).ratio()
        if score > best_score:
            best_score = score
            best = c
    return best

def fetch_paper_by_title(title: str) -> Optional[Dict[str, Any]]:
    """
    Try in order:
      1) /paper/search/match  (returns the single closest title match)
      2) /paper/search        (keyword search) -> pick best fuzzy title
      3) paper/ + id
    Returns a dict with common fields or None if nothing plausible found.
    """
    # 1) Exact title match endpoint (closest match)
    url_match = f"{S2_BASE}/paper/2cbb8de53759e75411bc528518947a3094fbce3a"
    
    r = _get(url_match, {"query": title, "fields": S2_FIELDS})
    data = r.json()

    # If endpoint returns a paper-like object with paperId, use it directly
    if isinstance(data, dict) and data.get("paperId"):
        paper = data
    else:
        # 2) Fallback: keyword search (top N)
        url_search = f"{S2_BASE}/paper/search"
        r = _get(url_search, {
            "query": title,
            "limit": 10,
            "fields": S2_FIELDS
        })
        data = r.json()
        candidates = data.get("data", []) if isinstance(data, dict) else []
        paper = _best_title_match(title, candidates)

    if not paper:
        return None

    # Normalize a compact structure for downstream use
    authors = [{"name": a.get("name"), "authorId": a.get("authorId")} for a in paper.get("authors", [])]
    metadata = {
        # "paperId": paper.get("paperId"),
        "corpusId": paper.get("corpusId") or (paper.get("externalIds") or {}).get("CorpusId"),
        "title": paper.get("title"),
        "abstract": paper.get("abstract"),
        "publication_year": paper.get("year"),
        "publicationDate": paper.get("publicationDate"),
        "venue": paper.get("venue") or (paper.get("journal", {}) or {}).get("name"),
        # "publicationTypes": paper.get("publicationTypes"),
        # "fieldsOfStudy": paper.get("fieldsOfStudy"),
        "cited_by_count": paper.get("citationCount"),
        "referenceCount": paper.get("referenceCount"),
        "doi": paper.get("doi") or (paper.get("externalIds") or {}).get("DOI"),
        # "courseid": 
        # "openAccessPdf": (paper.get("openAccessPdf") or {}).get("url"),
        "url": paper.get("url"),
        "externalIds": paper.get("externalIds"),
        "authors": authors,
        # "source": "Semantic Scholar Academic Graph",
    }
    return metadata

def get_paper_info(title):
    # if len(sys.argv) < 2:
    #     print("Usage: python s2_by_title.py \"<paper title>\"")
    #     sys.exit(1)
    # title = sys.argv[1]
    result = fetch_paper_by_title(title)
    if not result:
        print(json.dumps({"ok": False, "error": "No paper found for the given title."}, ensure_ascii=False, indent=2))
        sys.exit(2)
    
    # c = get_citations_by_year(f"DOI:{result["doi"]}")
    # print(json.dumps({"ok": True, "paper": result}, ensure_ascii=False, indent=2))
    if not result["publicationDate"]:
        result["publicationDate"] = f"{result['publication_year']}-06-01"
    if not result["doi"]:
        c = get_citations_by_year(f"CorpusId:{result['corpusId']}")
    else:
        c = get_citations_by_year(f"DOI:{result['doi']}")
    c2 = []
    for k, v in c.items():
        c2.append({"year": k, "cited_by_count": v})
    result["counts_by_year"] = c2
    return result    
    # print(json.dumps({"ok": True, "paper": result}, ensure_ascii=False, indent=2))
    
    # for year in sorted(c):
    #     print(year, c[year])

# if __name__ == "__main__":
#     main()

# from semanticscholar import SemanticScholar

# sch = SemanticScholar(api_key='ZjHfe1tvmR9k3CNPIk79i7LdmFiUyopfvydPAIhg')
# paper = sch.search_paper(
#     "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting",
#     fields=["title","year","venue","authors.name","citationCount","url","openAccessPdf"],
#     match_title=True  # internally uses the title-match endpoint
# )
# print(paper) 