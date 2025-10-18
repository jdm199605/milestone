import json
from typing import Iterable, Dict, Any, List


def load_papers(json_path: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def select_milestone_papers(
    papers: Iterable[Dict[str, Any]],
    *,
    top_k: int,
    weights: Dict[str, float],
    min_year: int,
    max_year: int,
) -> List[Dict[str, Any]]:
    papers = list(papers)
    if not papers:
        return []

    min_year = int(min_year)
    max_year = int(max_year)
    filtered = [
        paper for paper in papers
        if min_year <= int(paper.get("publication_year", 0)) <= max_year
    ]
    if not filtered:
        return []

    max_citations = max((paper.get("cited_by_count") or 0) for paper in papers) or 1
    total_weight = sum(weights.values()) or 1.0

    def scored(paper: Dict[str, Any]) -> Dict[str, Any]:
        norm_citations = (paper.get("cited_by_count") or 0)*10 / max_citations #15 for ai4db
        # print(norm_citations)
        if paper.get("p_score", 0.0) == 0.0:
            raw_score = 0.0
        else: 
            raw_score = (
                norm_citations * weights.get("citations", 0.0)
                + (paper.get("p_score") or 0.0) * weights.get("problemNovelty", 0.0)
                + (paper.get("m_score") or 0.0) * weights.get("methodNovelty", 0.0)
                + (paper.get("c_score") or 0.0) * weights.get("impact", 0.0)
            )
        paper_with_score = dict(paper)
        paper_with_score["score"] = (raw_score / total_weight) * 100.0
        # print(paper["title"], raw_score)
        return paper_with_score

    ranked = sorted((scored(p) for p in filtered), key=lambda x: x["score"], reverse=True)
    return ranked[:max(0, int(top_k))]


if __name__ == "__main__":
    topic = "QO"
    papers = load_papers(f"data/{topic}/{topic}_all_data.json")
    import time
    s = time.time()
    selected = select_milestone_papers(
        papers,
        top_k=20,
        weights={
            "citations": 10,
            "problemNovelty": 10,
            "methodNovelty": 15,
            "impact": 10,
        },
        min_year=2017,
        max_year=2024,
    )
    e = time.time()
    print(e-s)
    for rank, paper in enumerate(selected, 1):
        print(f"{rank:>2}. {paper['title']} - {paper["venue"]} ({paper['publication_year']})")
