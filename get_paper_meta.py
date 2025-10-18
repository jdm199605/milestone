from src.citation_impact.sem_meta import get_paper_info
from src.method_novelty.utility_function import paper_id_to_name
from src.utility import get_data_path
from src.citation_impact.cite_score import sem_entry
import json
# from src.citation_impact.sem_meta import get_paper_info

def gen_me(topic: str):
    met_path = get_data_path() / topic / f'{topic}_met_tax.json'
    lookups = paper_id_to_name(met_path)
    for key, value in lookups.items():
        c = get_meta(value)
        if not c:
            print(value)
        else:
            c["ori_title"] = value
            c["pid"] = key
        with open(f"{key}.json", "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False, indent=2)  # 

def get_meta(title):
    try:
        c2 = get_paper_info(title)
        # print(c2)
        # return score_
        return c2
    except Exception as e:
        print(e)
        # return 0.0
        return None
    
gen_me('VS')
