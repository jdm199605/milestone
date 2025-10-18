
from __future__ import annotations
# from dataclasses import dataclass
from typing import Dict, List, Set, Iterable
import re
# , Optional, Tuple, Iterable
# from collections import defaultdict
# import json
# import math
from datetime import date
from collections import Counter

from src.method_novelty.data_structure import MethodNode, MethodPaper, MethodTaxonomy
from src.method_novelty.utility_function import reduce_leaves_keep_cross_branches, load_method_taxonomy, map_papers_to_method_leaves, parse_date, dummy_embed

def _subtree_nodes_method(nid: str, method_tax: MethodTaxonomy) -> Set[str]:
    """All nodes in the subtree rooted at nid (including nid)."""
    out = {nid}
    stack = [nid]
    while stack:
        n = stack.pop()
        for c in method_tax.nodes[n].children:
            if c not in out:
                out.add(c)
                stack.append(c)
    return out



def _peers_in_node_before_method(
    nid: str,
    t: date,
    kb_papers: List[MethodPaper],
    method_tax: MethodTaxonomy
) -> List[MethodPaper]:
    """All prior papers in nid's subtree (time-aware)."""
    sub = _subtree_nodes_method(nid, method_tax)
    peers = []
    for q in kb_papers:
        if q.pub_date >= t:
            continue
        q_nodes = set(reduce_leaves_keep_cross_branches(q.method_assigned_leaves, method_tax))
        # include ancestors so inner nodes see descendants' papers
        for leaf in list(q_nodes):
            q_nodes.update(method_tax.ancestors(leaf))
        if q_nodes & sub:
            peers.append(q)
    return peers

# -------- M1: Temporal lead --------
def _signal_M1_lead_abs(
    p: MethodPaper, nid: str, kb_papers: List[MethodPaper], method_tax: MethodTaxonomy
) -> float:
    peers = _peers_in_node_before_method(nid, p.pub_date, kb_papers, method_tax)
    N = len(peers)
    if N == 0:
        return 1.0
    earlier = sum(1 for q in peers if q.pub_date < p.pub_date)
    rank = 1 + earlier
    return 1.0 - (rank - 1) / (N + 1.0)

# -------- M2: Token rarity vs. modal prior --------
def _idf_abs(prior_sets: List[Set[str]]) -> Dict[str, float]:
    N = len(prior_sets)
    from collections import Counter
    df = Counter()
    for s in prior_sets:
        for x in set(s):
            df[x] += 1
    import math as _m
    return {k: _m.log((N + 1) / (v + 1)) + 1.0 for k, v in df.items()}

def _modal_prior_tokens_abs(prior_sets: List[Set[str]]) -> Set[str]:
    if not prior_sets:
        return set()
    from collections import Counter
    df = Counter()
    for s in prior_sets:
        df.update(set(s))
    vals = sorted(df.values())
    med = vals[len(vals)//2] if vals else 0
    return {k for k, v in df.items() if v >= med and v > 0}

def _idf_cosine_distance_abs(A: Set[str], B: Set[str], idf_map: Dict[str, float]) -> float:
    wx = {k: idf_map.get(k, 0.0) for k in A}
    wy = {k: idf_map.get(k, 0.0) for k in B}
    dot = sum(wx[k] * wy.get(k, 0.0) for k in wx)
    import math as _m
    nx = _m.sqrt(sum(v*v for v in wx.values())) or 1.0
    ny = _m.sqrt(sum(v*v for v in wy.values())) or 1.0
    sim = dot / (nx * ny)
    return 1.0 - sim  # distance

def _signal_M2_tokens_abs(
    p: MethodPaper, nid: str, kb_papers: List[MethodPaper], method_tax: MethodTaxonomy, alpha: float = 0.5
) -> float:
    peers = _peers_in_node_before_method(nid, p.pub_date, kb_papers, method_tax)
    prior_sets = [q.method_tokens or set() for q in peers]
    P = p.method_tokens or set()
    if not prior_sets:
        return 1.0 if P else 0.75
    modal = _modal_prior_tokens_abs(prior_sets)
    idf_map = _idf_abs(prior_sets)
    # Jaccard
    inter = len(P & modal)
    union = len(P | modal) or 1
    jacc = 1.0 - inter / union
    # IDF cosine
    idfd = _idf_cosine_distance_abs(P, modal, idf_map)
    return alpha * jacc + (1.0 - alpha) * idfd


def _signal_B_relation_rarity(
    nid: str, t: date, kb_papers: List[MethodPaper], method_tax: MethodTaxonomy
) -> float:
    """
    Among siblings present before t, how rare is nid's relation_to_parent.type?
    rarity = 1 - count(type_of_nid) / sum_counts, computed over siblings that
    have at least one prior paper in their subtree.
    If there are no active siblings before t -> return 1.0.
    """
    node = method_tax.nodes[nid]
    parent = node.parent_id
    if parent is None:
        return 0.5  # root has no relation type; neutral score
    my_type = node.relation_to_parent or "unknown"

    counts: Counter = Counter()
    for sib in method_tax.nodes[parent].children:
        # consider siblings (including nid) that have prior papers
        prior = _peers_in_node_before_method(sib, t, kb_papers, method_tax)
        if prior:
            rel = method_tax.nodes[sib].relation_to_parent or "unknown"
            counts[rel] += 1

    total = sum(counts.values())
    if total == 0:
        return 1.0
    my_count = counts.get(my_type, 0)
    return 1.0 - (my_count / total)

# ---------------- C: Local sparsity among siblings ----------------
def _signal_C_local_sparsity(
    nid: str, t: date, kb_papers: List[MethodPaper], method_tax: MethodTaxonomy
) -> float:
    """
    k = number of sibling children (excluding nid) that already had papers before t.
    sparsity = 1/(1+k).  Fewer active siblings ⇒ higher score.
    """
    node = method_tax.nodes[nid]
    parent = node.parent_id
    if parent is None:
        return 0.5  # root: neutral
    k = 0
    for sib in method_tax.nodes[parent].children:
        if sib == nid:
            continue
        if _peers_in_node_before_method(sib, t, kb_papers, method_tax):
            k += 1
    return 1.0 / (1.0 + k)

# ---------------- F: Depth-increment novelty ----------------
def _signal_F_depth_increment(
    nid: str, t: date, kb_papers: List[MethodPaper], method_tax: MethodTaxonomy, require_parent_prior: bool = True
) -> float:
    """
    1.0 if nid's subtree had no prior papers before t (first in this child),
    optionally requiring that the parent DID have prior papers (frontier pushing).
    Otherwise 0.0.
    """
    had_child_prior = len(_peers_in_node_before_method(nid, t, kb_papers, method_tax)) > 0
    if had_child_prior:
        return 0.0
    parent = method_tax.nodes[nid].parent_id
    if not require_parent_prior or parent is None:
        return 1.0
    had_parent_prior = len(_peers_in_node_before_method(parent, t, kb_papers, method_tax)) > 0
    return 1.0 if had_parent_prior else 0.0


def _per_node_abs_method_score(
    p: MethodPaper,
    nid: str,
    kb_papers: List[MethodPaper],
    method_tax: MethodTaxonomy,
    w_M1: float = 0.30,
    w_M2: float = 0.30,
    w_B:  float = 0.20,
    w_C:  float = 0.10,
    w_F:  float = 0.10,
) -> float:
    m1 = _signal_M1_lead_abs(p, nid, kb_papers, method_tax)
    m2 = _signal_M2_tokens_abs(p, nid, kb_papers, method_tax)
    b  = _signal_B_relation_rarity(nid, p.pub_date, kb_papers, method_tax)
    c  = _signal_C_local_sparsity(nid, p.pub_date, kb_papers, method_tax)
    f  = _signal_F_depth_increment(nid, p.pub_date, kb_papers, method_tax, require_parent_prior=True)
    return w_M1*m1 + w_M2*m2 + w_B*b + w_C*c + w_F*f


def _paths_from_method_assignment(p: MethodPaper, method_tax: MethodTaxonomy) -> List[List[str]]:
    """Paths (leaf → ... → root) for each assigned method leaf."""
    paths = []
    for leaf in reduce_leaves_keep_cross_branches(p.method_assigned_leaves, method_tax):
        paths.append([leaf] + method_tax.ancestors(leaf))
    return paths

def _aggregate_marginal_abs_method(
    p: MethodPaper, node_scores: Dict[str, float], method_tax: MethodTaxonomy
) -> float:
    """Marginal-gain aggregation along each path; average across paths."""
    paths = _paths_from_method_assignment(p, method_tax)
    if not paths:
        return 0.0
    total = 0.0
    for path in paths:
        acc = 0.0
        child = None
        for i, nid in enumerate(path):
            s = node_scores.get(nid, 0.0)
            if i == 0:
                acc += s
            else:
                acc += max(0.0, s - (child if child is not None else 0.0))
            child = s
        total += acc
    return total / len(paths)

def absolute_method_novelty(
    p: MethodPaper,
    kb_papers: List[MethodPaper],
    method_tax: MethodTaxonomy,
    *,
    w_M1: float = 0.30,
    w_M2: float = 0.30,
    w_B:  float = 0.20,
    w_C:  float = 0.10,
    w_F:  float = 0.10,
) -> float:
    """
    S_abs using:
      - M1: temporal lead
      - M2: token rarity
      - B : rarity of relation_to_parent.type among active siblings (time-aware)
      - C : local sparsity among siblings
      - F : depth-increment novelty (first in child; parent had prior)
    Aggregation: marginal along each leaf→root path, averaged across paths.
    """
    nodes_to_score: Set[str] = set()
    for leaf in reduce_leaves_keep_cross_branches(p.method_assigned_leaves, method_tax):
        nodes_to_score.add(leaf)
        nodes_to_score.update(method_tax.ancestors(leaf))

    node_scores: Dict[str, float] = {}
    for nid in nodes_to_score:
        node_scores[nid] = _per_node_abs_method_score(
            p, nid, kb_papers, method_tax,
            w_M1=w_M1, w_M2=w_M2, w_B=w_B, w_C=w_C, w_F=w_F
        )

    final = _aggregate_marginal_abs_method(p, node_scores, method_tax)
    return max(0.0, min(1.0, final))


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def _tokenize_method_text(text: str) -> Set[str]:
    return {match.group(0).lower() for match in _TOKEN_PATTERN.finditer(text or "")}


def _node_method_tokens(node: MethodNode) -> Set[str]:
    tokens: Set[str] = set()

    def _consume(value) -> None:
        if not value:
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                _consume(item)
        else:
            tokens.update(_tokenize_method_text(str(value)))

    _consume(node.node_id)
    _consume(node.description)
    _consume(node.pros)
    _consume(node.cons)
    return tokens


def absolute_method_entry(method_json_path, pub_date_map, target_id):
    method_tax, method_json = load_method_taxonomy(method_json_path)

    # 2) Map any papers listed in the taxonomy (index field)
    paper_to_method = map_papers_to_method_leaves(method_json, method_tax)

    # node_token_cache: Dict[str, Set[str]] = {
    #     nid: _node_method_tokens(node) for nid, node in method_tax.nodes.items()
    # }

    kb: List[MethodPaper] = []
    for i, (pid, leaves) in enumerate(list(paper_to_method.items())):
        nodes_for_pid = set(leaves)
        for leaf in list(leaves):
            nodes_for_pid.update(method_tax.ancestors(leaf))
        method_tokens = set()
        # for nid in nodes_for_pid:
        #     method_tokens.update(node_token_cache.get(nid, set()))
        if not method_tokens:
            method_tokens = {pid.lower()}
        kb.append(MethodPaper(
            paper_id=pid,
            pub_date=parse_date(pub_date_map[pid]),
            method_assigned_leaves=leaves,
            embedding_method=dummy_embed(pid),            # TODO: real method embeddings
            method_tokens=method_tokens
        ))
        
    lookup = {p.paper_id: p for p in kb}
    
    S_abs = absolute_method_novelty(
        p=lookup[target_id],
        kb_papers=kb,
        method_tax=method_tax,
        w_M1=0.30, w_M2=0.30, w_B=0.20, w_C=0.10, w_F=0.10
    )
    
    return S_abs
    
    
