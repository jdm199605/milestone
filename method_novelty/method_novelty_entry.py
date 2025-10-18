from src.method_novelty.abs_score import absolute_method_entry
from src.method_novelty.ctx_score import context_entry

def met_novel_entry(prob_json_path, method_json_path, pub_date_map, target_id):
    S_abs = absolute_method_entry(method_json_path, pub_date_map, target_id)
    S_con = context_entry(prob_json_path, method_json_path, pub_date_map, target_id)
    w_abs = 0.5
    w_con = 0.5
    S_method = w_abs * S_abs + w_con * S_con
    # print(f"S_abs (absolute): {S_abs:.3f}")
    # print(f"S_con (context):  {S_con:.3f}")
    # print(f"S_method (final): {S_method:.3f}  [w_abs={w_abs}, w_con={w_con}]")
    return S_abs, S_con, S_method