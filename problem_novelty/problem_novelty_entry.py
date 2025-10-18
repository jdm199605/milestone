
from typing import Dict, Optional
from src.problem_novelty.prob_score import run_pipeline


def prob_novel_entry(
    json_path: str,
    pub_date_map: Dict[str, str],
    target_pid: str,
    aggregator: str = "marginal",
    scope_node_id: Optional[str] = None,
):
    problem_score, _ = run_pipeline(
        json_path,
        pub_date_map,
        target_pid,
        aggregator=aggregator,
        scope_node_id=scope_node_id,
    )
    return problem_score
