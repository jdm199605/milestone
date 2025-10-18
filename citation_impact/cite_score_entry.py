from src.method_novelty.utility_function import paper_id_to_name
from src.utility import get_data_path
from src.citation_impact.cite_score import single_paper_impact_from_openalex
# from src.citation_impact.sem_meta import get_paper_info

# def cite_impact(topic: str, target_id):
#     met_path = get_data_path() / topic / f'{topic}_met_tax.json'
#     lookups = paper_id_to_name(met_path)
    
#     # search_openalex(lookups.values())
#     # get_paper_info("An Efficient and Robust Framework for Approximate Nearest Neighbor Search with Attribute Constraint")
#     # for key, value in lookups.items():
#     # for value in ["AnalyticDB-V: A Hybrid Analytical Engine Towards Query Fusion for Structured and Unstructured Data"]:
#     value = lookups[target_id]
#     try:
#         # print(value)
#         return sem_entry(value)["Impact"]
#     except Exception as e:
#         print(value, e)
#         return 0.0
    # for value in lookups.values():
        # try:
        #     print(value, openalex_entry(value)["Impact"])
        # except Exception as e:
        #     print(value, e)
        # break
        
def cite_impact(paper_info):
    return single_paper_impact_from_openalex(paper_info)['Impact']
# get_paper_info2('VS')
