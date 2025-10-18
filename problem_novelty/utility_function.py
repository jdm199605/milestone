from __future__ import annotations
# from dataclasses import dataclass
from datetime import date
# from collections import Counter
# from functools import lru_cache
# from math import log, sqrt, exp
from typing import Dict, List, Set, Iterable, Optional, Tuple
from collections import defaultdict
import json
from src.problem_novelty.data_structure import Taxonomy, Node, Paper



def parse_date(iso: str) -> date:
    y, m, d = [int(x) for x in iso.split("-")]
    return date(y, m, d)

def load_taxonomy(json_path: str) -> Tuple[Taxonomy, dict]:
    with open(json_path, "r") as f:
        tax_json = json.load(f)

    nodes: Dict[str, Node] = {}

    def collect_nodes(node, parent_id: Optional[str]):
        node_id = ''
        rel_type = None
        if "relation_to_parent" in node and isinstance(node["relation_to_parent"], dict):
            rel_type = node["relation_to_parent"].get("type")
        if "input" in node:
            input = node["input"]
            output = node["output"]
            description = node["description"]
            node_id = node["name"]
        else:
            input = ""
            output = ""
            description = ""
            rel_type = "specialization-of"
            node_id = node["papers"][0]
            
        if node_id not in nodes:
            nodes[node_id] = Node(node_id=node_id, parent_id=parent_id, children=[], relation_to_parent=rel_type, input=input, output=output, description=description)
        # else:
        #     nodes[node_id].parent_id = parent_id
        #     nodes[node_id].relation_to_parent = rel_type or nodes[node_id].relation_to_parent
        for child in node.get("children", []):
            _rel_type = None
            if "relation_to_parent" in child and isinstance(child["relation_to_parent"], dict):
                _rel_type = child["relation_to_parent"].get("type")
                
            if "input" in child:
                child_id = child["name"]
                input = child["input"]
                output = child["output"]
                description = child["description"]
            else:
                input = ""
                output = ""
                description = ""
                rel_type = "specialization-of"
                child_id = child["papers"][0]
            
            if child_id not in nodes:
                nodes[child_id] = Node(child_id, parent_id=node_id, children=[], relation_to_parent=_rel_type, input=input, output=output, description=description)
            if child_id not in nodes[node_id].children:
                nodes[node_id].children.append(child_id)
            collect_nodes(child, node_id)

    collect_nodes(tax_json, None)
    return Taxonomy(nodes), tax_json


def reduce_leaves_keep_cross_branches(leaves, tax):
    """
    Keep all leaves that are not ancestors of another chosen leaf.
    Effectively: keep the per-branch deepest assignments,
    and keep all branches (cross-listing preserved).
    """
    leaves = set(leaves)
    keep = set(leaves)
    anc_cache = {n: set(tax.ancestors(n)) for n in leaves}
    for a in list(leaves):
        for b in list(leaves):
            if a == b:
                continue
            if a in anc_cache[b]:  # a is ancestor of b
                keep.discard(a)
                break
    return keep


def map_papers_to_leaves(tax_json, tax: Taxonomy) -> Dict[str, Set[str]]:
    tmp_map: Dict[str, Set[str]] = defaultdict(set)

    def traverse(node):
        if "name" in node:
            node_id = node["name"]
        else:
            node_id = node["papers"][0]
        
        for pid in node.get("papers", []):
            target_node_id = node_id if node_id != pid else (tax.nodes[node_id].parent_id or node_id)
            tmp_map[pid].add(target_node_id)
        for child in node.get("children", []):
            traverse(child)

    traverse(tax_json)
    
    reduced_map = {}
    for pid, leaves in tmp_map.items():
        reduced_map[pid] = reduce_leaves_keep_cross_branches(leaves, tax)
    return reduced_map

def build_papers(pub_date_map: Dict[str, str], paper_to_leaves: Dict[str, Set[str]]) -> List[Paper]:
    papers: List[Paper] = []
    for pid, leaves in paper_to_leaves.items():
        iso = pub_date_map.get(pid)
        if not iso:
            continue
        papers.append(
            Paper(
                paper_id=pid,
                pub_date=parse_date(iso),
                assigned_leaves=leaves,
                constraints=set(),
                embedding_io=None
            )
        )
    return papers

def get_prob_paper_and_tax(json_path, pub_date_map):
    # 1) load taxonomy
    tax, tax_json = load_taxonomy(json_path)

    # 2) map papers → leaves
    paper_to_leaves = map_papers_to_leaves(tax_json, tax)

    # 3) build Paper objects
    all_papers = build_papers(pub_date_map, paper_to_leaves)

    # 4) run novelty scoring
    lookup = {p.paper_id: p for p in all_papers}
    
    return lookup, tax
