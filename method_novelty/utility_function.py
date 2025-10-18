
from __future__ import annotations
# from dataclasses import dataclass
from typing import Dict, List, Set, Iterable, Tuple, Optional
# , Optional, Tuple, Iterable
from collections import defaultdict
import json
import math
from datetime import date
from collections import Counter

from src.method_novelty.data_structure import MethodNode, MethodPaper, MethodTaxonomy

def dummy_embed(text: str) -> List[float]:
        v = [0.0]*16
        for i, ch in enumerate(text or ""):
            v[i % 16] += (ord(ch) % 53) * 0.01
        n = math.sqrt(sum(x*x for x in v)) or 1.0
        return [x/n for x in v]

def parse_date(iso: str) -> date:
    y, m, d = [int(x) for x in iso.split("-")]
    return date(y, m, d)

def reduce_leaves_keep_cross_branches(leaves: Iterable[str], tax: MethodTaxonomy) -> Set[str]:
    """
    Keep per-branch deepest assignments; drop any node that is an ancestor of another
    chosen node (within the method taxonomy).
    """
    leaves = set(leaves or [])
    keep = set(leaves)
    anc_cache = {n: set(tax.ancestors(n)) for n in leaves}
    for a in list(leaves):
        for b in list(leaves):
            if a == b:
                continue
            if a in anc_cache[b]:
                keep.discard(a)
                break
    return keep

def map_papers_to_method_leaves(method_json: dict, method_tax: MethodTaxonomy) -> Dict[str, Set[str]]:
    """
    Parse the `"papers"` lists in the taxonomy JSON to build:
        {paper_id -> set(method_nodes)}
    Then reduce per-branch to deepest nodes.
    """
    raw: Dict[str, Set[str]] = defaultdict(set)

    def walk(node: dict):
        if "name" in node:
            nid = node["name"]
        else:
            nid = node["papers"][0]
        # nid = node["name"]
        # if len(node["children"]) == 0:
        #    if len(node["papers"]) == 1:
        #        nid = node["papers"][0]
        #    else:
        #        raise f"wrong structure in method tax... for {nid}"
        for pid in node.get("papers", []) or []: #TODO: paper in method taxonomy is stored in `index' instead of `papers`
            # If node_id equals pid (paper wrapper leaf), use its parent; else use node itself.
            target = nid if nid != pid else (method_tax.nodes[nid].parent_id or nid)
            raw[pid].add(target)
        for child in node.get("children", []) or []:
            walk(child)

    walk(method_json)
    # reduce to deepest per branch
    out: Dict[str, Set[str]] = {}
    for pid, leaves in raw.items():
        out[pid] = reduce_leaves_keep_cross_branches(leaves, method_tax)
    return out

def load_method_taxonomy(json_path: str) -> Tuple[MethodTaxonomy, dict]:
    """
    Parse a vector-search method taxonomy JSON into Taxonomy.
    Expected fields: "name", optional "children", optional "relation_to_parent", optional "papers"
    """
    with open(json_path, "r", encoding="utf-8") as f:
        method_json = json.load(f)

    nodes: Dict[str, MethodNode] = {}

    def walk(node: dict, parent_id: Optional[str]) -> None:
        rel_type = None
        if "relation_to_parent" in node and isinstance(node["relation_to_parent"], dict):
            rel_type = node["relation_to_parent"].get("type")
            
        if "name" in node:
            node_id = node["name"]
            pros = node["pros"]
            cons = node["cons"]
            description = node["description"]
        else:
            node_id = node["papers"][0]
            rel_type = "specialization-of"
            pros = ""
            cons = ""
            description = ""
        # if len(node["children"]) == 0:
        #     if len(node["papers"]) == 1:
        #         node_id = node["papers"][0]
        #     else:
        #         raise f"wrong structure in method tax... for {node_id}"
        

        
        
        if node_id not in nodes:
            # TODO: generate the method embeddings
            nodes[node_id] = MethodNode(node_id=node_id, parent_id=parent_id, children=[], relation_to_parent=rel_type, pros=pros, cons=cons, description=description)
        # else:
        #     nodes[node_id].parent_id = parent_id
        #     nodes[node_id].relation_to_parent = rel_type or nodes[node_id].relation_to_parent

        for child in node.get("children", []) or []:
            _rel_type = None
            
            if "relation_to_parent" in child and isinstance(child["relation_to_parent"], dict):
                _rel_type = child["relation_to_parent"].get("type")
                
            if "name" in child:
                child_id = child["name"]
                pros = child["pros"]
                cons = child["cons"]
                description = child["description"]
            else:
                child_id = child["papers"][0]
                rel_type = "specialization-of"
                pros = ""
                cons = ""
                description = ""
            
                
            if child_id not in nodes:
                nodes[child_id] = MethodNode(node_id=child_id, parent_id=node_id, children=[], relation_to_parent=_rel_type, pros=pros, cons=cons, description=description)
            if child_id not in nodes[node_id].children:
                nodes[node_id].children.append(child_id)
            walk(child, node_id)

    walk(method_json, None)
    
    return MethodTaxonomy(nodes), method_json

def get_method_paper_and_tax(json_path, pub_date):
    method_tax, method_json = load_method_taxonomy(json_path)

    # 2) Map any papers listed in the taxonomy (index field)
    paper_to_method = map_papers_to_method_leaves(method_json, method_tax)

    # 3) Tiny demo KB (replace with your real data)
    
    kb: List[MethodPaper] = []
    for i, (pid, leaves) in enumerate(list(paper_to_method.items())):
        kb.append(MethodPaper(
            paper_id=pid,
            pub_date=parse_date(pub_date[pid]),          # TODO: real dates
            method_assigned_leaves=leaves,
            embedding_method=dummy_embed(pid),            # TODO: real method embeddings
            method_tokens={pid.lower()}                   # TODO: real method tokens
        ))
    
    # 4) run novelty scoring
    lookup = {p.paper_id: p for p in kb}
    return lookup, method_tax

def paper_id_to_name(json_path):
    
    with open(json_path, "r", encoding="utf-8") as f:
        method_json = json.load(f)

    nodes: Dict[str, str] = {}
    
    def collect_leaf_titles(node, mapping):
        if isinstance(node, dict):
            if node.get("is_leaf") and node.get("papers"):
                title = node.get("title") or node.get("name")
                mapping[node["papers"][0]] = title
            for child in node.get("children", []):
                collect_leaf_titles(child, mapping)
        elif isinstance(node, list):
            for item in node:
                collect_leaf_titles(item, mapping)
                
    collect_leaf_titles(method_json, nodes)

    # def walk(node: dict) -> None:
    #     node_id = node["name"]
    #     if len(node["children"]) == 0:
    #         if len(node["papers"]) == 1:
    #             # if node["papers"][0] in nodes:
    #             #     print("IN IT!!!")
    #             nodes[node["papers"][0]] = node_id
    #         else:
    #             raise f"wrong structure in method tax... for {node_id}"

    #     for child in node.get("children", []) or []:
    #         child_id = child["name"]
    #         if len(child["children"]) == 0:
    #             if len(child["papers"]) == 1:
    #                 # if node["papers"][0] in nodes: # one paper assign to many nodes.
    #                 #     print("IN IT!!!")
    #                 nodes[child["papers"][0]] = child_id
    #             else:
    #                 raise f"wrong structure in method tax... for {child_id}"
    #         walk(child)
    # walk(method_json)
    
    return nodes