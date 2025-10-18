from src.method_novelty.utility_function import paper_id_to_name
from src.utility import get_data_path
from src.citation_impact.cite_score import sem_entry
from src.citation_impact.sem_meta import get_paper_info
from tqdm import tqdm
import json

def paper_info(title):
    try:
        c2 = get_paper_info(title)
        return c2
    except Exception as e:
        print(e)
        return None
    
def collect_paper_names(topic: str):
    met_path = get_data_path() / topic / f'{topic}_met_tax.json'
    lookups = paper_id_to_name(met_path)
    names = []
    infos = []
    keys = []
    for k, v in lookups.items():
        names.append(v)
        keys.append(k)
    i_ = 0
    for name in tqdm(names, desc="collect paper from semantic shcolar"):
        v = paper_info(name)
        if v is None:
            v2 = {keys[i_]: {'title': name}}
            print("not found:", keys[i_], name)
        else:
            v2 = {keys[i_]:v}
        infos.append(v2)
        i_ += 1    
        # names.append(v)
    with open(get_data_path() / topic / f"{topic}_paper.json", "w", encoding="utf-8") as f:
        json.dump(infos, f, ensure_ascii=False, indent=2)  # 
    
    # paper_info()
def collect_from_list():
    paper_list = ["Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs", "Billion-Scale Similarity Search with GPUs"]
    
    infos = []
    for paper in paper_list:
        v = paper_info(paper[1])
        v2 = {paper[0]: v}
        infos.append(v2)
    with open("ai4db_paper_temp.json", "w", encoding="utf-8") as f:
        json.dump(infos, f, ensure_ascii=False, indent=2)  #    
        

# collect_paper_names('QO')
collect_from_list()
        


        

