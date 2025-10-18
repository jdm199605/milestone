from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Optional
# , Tuple, Iterable
# from collections import defaultdict
# import json
# import math
from datetime import date
from collections import Counter

@dataclass
class PaperLeaves:
    paper_id: str
    pub_date: date
    method_assigned_leaves: Set[str]
    problem_assigned_leaves: Set[str]
    
    
@dataclass
class MethodNode:
    node_id: str
    parent_id: Optional[str]
    children: List[str]
    pros: List[str]
    cons: List[str]
    description: str
    relation_to_parent: Optional[str] = None
    # Optional: store a prototype embedding for the method node (if you have it)
    embedding_method: Optional[List[float]] = None
    

@dataclass
class MethodPaper:
    paper_id: str
    pub_date: date
    method_assigned_leaves: Set[str]                  # reduced, per-branch deepest (no ancestors)
    embedding_method: Optional[List[float]] = None    # method-centric embedding (title+method section)
    method_tokens: Optional[Set[str]] = None          # optional primitives
    method_graph: Optional[object] = None             # optional structure/motifs
    perf_points: Optional[List[dict]] = None          # optional metrics
    claims: Optional[Set[str]] = None                 # optional claims
    # we can get these information based on id from taxonomy tree
    # pros: Optional[List[str]]                         
    # cons: Optional[List[str]]
    # description: Optional[str]
    


class MethodTaxonomy:
    def __init__(self, nodes: Dict[str, MethodNode]) -> None:
        self.nodes = nodes  # dict[node_id] -> Node

    def ancestors(self, node_id: str) -> List[str]:
        """Return chain from parent up to root (child→...→root, excluding node_id)."""
        res = []
        cur = self.nodes[node_id].parent_id
        while cur is not None:
            res.append(cur)
            cur = self.nodes[cur].parent_id
        return res

    def depth(self, node_id: str) -> int:
        return len(self.ancestors(node_id))

    def path_distance(self, a: str, b: str) -> int:
        """
        Shortest edge distance between two nodes via LCA on ancestor chains.
        0 if a==b; large sentinel if nodes not connected/missing.
        """
        if a == b:
            return 0
        if a not in self.nodes or b not in self.nodes:
            return 10**9

        chain_a = [a] + self.ancestors(a)  # child→...→root
        chain_b = [b] + self.ancestors(b)
        set_a = set(chain_a)
        for db, node in enumerate(chain_b):
            if node in set_a:
                da = chain_a.index(node)
                return da + db
        return 10**9