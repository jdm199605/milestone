from src.method_novelty.utility_function import paper_id_to_name
from src.utility import get_data_path
from src.problem_novelty.problem_novelty_entry import prob_novel_entry
from src.method_novelty.method_novelty_entry import met_novel_entry
from src.citation_impact.cite_score_entry import cite_impact
from src.citation_impact.sem_meta import get_paper_info
import json

def load_paper_publication_dates(path) :
    """Return {paper_id: publicationDate} pairs from the AI4DB paper metadata file."""
    raw = json.loads(path.read_text())
    paper_dates = {}
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        for paper_id, metadata in entry.items():
            if isinstance(metadata, dict):
                date = metadata.get("publicationDate")
                if date:
                    paper_dates[paper_id] = date
    return raw, paper_dates

def select_item(info, key):
    for entry in info:
        if not isinstance(entry, dict):
            continue
        for paper_id, metadata in entry.items():
            if paper_id == key:
                return metadata
    return {}


import math

def _sigmoid(x): 
    return 1.0/(1.0+math.exp(-x))

def novelty_boost_from_trajectory(counts_by_year, k=2, w=3, tau=10, eps=1e-6):
    # counts_by_year: list of {"year": int, "cited_by_count": int}
    if not counts_by_year: 
        return 0.0, 0.0, 0.0, 0.0
    series = sorted([(int(x["year"]), float(x.get("cited_by_count",0))) for x in counts_by_year if "year" in x])
    print(series)
    c = [v for _,v in series]
    C = sum(c)
    if C < tau: 
        return 0.0, 0.0, 0.0, C
    early = c[:k+1]                 # years 0..k
    late  = c[k+1:k+1+w] or [0.0]   # years k+1..k+w
    EAF = sum(early)/(C+eps)
    LG  = (sum(late)/len(late)) - (sum(early)/max(1,len(early)))
    # sleeping-beauty proxy
    t0 = series[0][0]
    t_peak, h = max(series, key=lambda x: x[1])
    a = (t_peak - t0)
    SB_star = (a * h) / (C + eps)
    if LG <= 0:   # no awakening → no boost
        return 0.0, EAF, LG, C
    # combine with sigmoids
    alpha1, alpha2, alpha3 = 3.0, 3.0, 2.0
    B = _sigmoid(alpha1*(0.3 - EAF)) * _sigmoid(alpha2*LG) * _sigmoid(alpha3*SB_star)
    return B, EAF, LG, C

def apply_delayed_recognition_boost(row, prob_weight=1, meth_weight=1):
    B, EAF, LG, C = novelty_boost_from_trajectory(row.get("counts_by_year", []))
    prob_adj  = row["p_score"] * (1 + prob_weight * B)
    meth_adj  = row["m_score"] * (1 + meth_weight * B)
    # cap to avoid runaway boosts
    prob_adj = min(prob_adj, 1.0)
    meth_adj = min(meth_adj, 1.0)
    return prob_adj, meth_adj, B, EAF, LG, C

def compute_all_scores(topic: str):
    
    import time
    s = time.time()
    paper_path = get_data_path() / topic / f'{topic}_paper.json'
    info_all, pub_date_map = load_paper_publication_dates(paper_path)
    prob_json_path = get_data_path() / topic / f'{topic}_prob_tax.json'
    met_json_path = get_data_path() / topic / f'{topic}_met_tax.json'
    final_data = get_data_path() / topic / f'{topic}_all_data.json'
    # lookup = paper_id_to_name(met_json_path)
    all_papers = []
    for key in pub_date_map.keys():
        # AI4DB
        # if key in ["ed1852ea","40813852","c582ba14","f1cb314a","a1cdbfe2","7e448815","a1e9b0de","4a9647b5"
        #                   ,"f9e876cb","139434f4", "5f55f493", "a803c86b", "dffa25b5", "6842e8e5","442f0b7f", 
        #                   "d617284c", "ca6755b2", "e3390518", "e9315c26"]:
        #     continue
        
        # QO
        if key in ["7e448815", "705cade8", "cee5b5ad", "64c50264", "18297bb5", "a1e9b0de", "dbc8464c", "a803c86b","32df3a62","442f0b7f","6842e8e5"]:
            continue
        
        # VS e96924a5 to remove
        # if key in ["e96924a5"]:
        #     continue
        basic_info = select_item(info_all, key)
        prob_score = prob_novel_entry(prob_json_path, pub_date_map, key, scope_node_id="Semantic-preserving SQL rewriting")
        if prob_score == 0:
            m_abs, m_con = 0, 0 
            impact = 0
        else:
            m_abs, m_con, m_final = met_novel_entry(prob_json_path, met_json_path, pub_date_map, key)
            impact = cite_impact(basic_info)
        # print(basic_info['title'], impact)
        # 
        # impact = 10
        # print(prob_score, m_abs, m_con, impact)
        # print(basic_info)
        # break
        
        basic_info["m_abs"] = m_abs
        basic_info["m_cont"] = m_con
        basic_info["m_score"] = 0.5*m_abs + 0.5*m_con
        basic_info["p_score"] = prob_score
        basic_info["c_score"] = impact
        # prob_adj, meth_adj, B, EAF, LG, C = apply_delayed_recognition_boost(basic_info)
        
        # basic_info["p_score"] = prob_adj
        # basic_info["m_score"] = meth_adj
        # basic_info["novelty_boost"] = B
        # basic_info["early_attention_frac"] = EAF
        # basic_info["late_gain"] = LG

        basic_info["id"] = key
        all_papers.append(basic_info)
       
    e = time.time()
    print(e-s)
    with open(final_data, "w", encoding="utf-8") as f:
        json.dump(all_papers, f, ensure_ascii=False, indent=2)  # indent=2 makes it pretty
        

compute_all_scores('QO')