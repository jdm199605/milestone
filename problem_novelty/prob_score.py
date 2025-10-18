from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from collections import Counter
from functools import lru_cache
from math import log, sqrt, exp
from typing import Dict, List, Set, Iterable, Optional, Tuple
from collections import defaultdict
import json

from src.problem_novelty.data_structure import Paper, Taxonomy, Node
from src.problem_novelty.utility_function import build_papers, load_taxonomy, map_papers_to_leaves


# =========================
# Membership helpers
# =========================

def nodes_for_paper(p: Paper, tax: Taxonomy) -> List[str]:
    node_set: Set[str] = set()
    for leaf in p.assigned_leaves:
        node_set.add(leaf)
        node_set.update(tax.ancestors(leaf))
    # deepest first for determinism
    return sorted(node_set, key=lambda nid: tax.depth(nid), reverse=True)

def all_paths_for_paper(p: Paper, tax: Taxonomy) -> List[List[str]]:
    # Each path is [leaf, ..., root] (deepest -> root)
    paths: List[List[str]] = []
    for leaf in p.assigned_leaves:
        paths.append([leaf] + tax.ancestors(leaf))
    # Optional dedupe of identical paths:
    uniq = []
    seen = set()
    for path in paths:
        key = tuple(path)
        if key not in seen:
            uniq.append(path)
            seen.add(key)
    return uniq

@lru_cache(maxsize=None)
def paper_node_membership_cached(p_id: str, assigned_leaves_tuple: Tuple[str, ...], tax_key: int, *, _tax_ref: Taxonomy=None) -> Set[str]:
    # Internal cache helper; you normally won’t call this directly.
    # tax_key can be id(tax) when invoking; _tax_ref must be passed too.
    node_set: Set[str] = set(assigned_leaves_tuple)
    for leaf in assigned_leaves_tuple:
        node_set.update(_tax_ref.ancestors(leaf))
    return node_set

def paper_node_membership(p: Paper, tax: Taxonomy) -> Set[str]:
    # Thin wrapper that makes a hashable call to the cached variant
    return paper_node_membership_cached(
        p.paper_id,
        tuple(sorted(p.assigned_leaves)),
        id(tax),
        _tax_ref=tax
    )


# =========================
# Peer selection (time-aware)
# =========================

def peers_in_node_before(nid: str, all_papers: Iterable[Paper], tax: Taxonomy, t: date) -> List[Paper]:
    sub = tax.subtree_nodes(nid)
    peers: List[Paper] = []
    for q in all_papers:
        if q.pub_date >= t:
            continue
        mem = paper_node_membership(q, tax)
        if mem & sub:
            peers.append(q)
    return peers


# =========================
# Distances / utilities
# =========================

def jaccard_distance(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return 1.0 - (inter / union) if union else 0.0

def cosine_distance_weight_maps(x: Dict[str, float], y: Dict[str, float]) -> float:
    if not x and not y:
        return 0.0
    dot = 0.0
    for k, vx in x.items():
        dot += vx * y.get(k, 0.0)
    nx = sqrt(sum(v*v for v in x.values()))
    ny = sqrt(sum(v*v for v in y.values()))
    if nx == 0.0 or ny == 0.0:
        return 1.0 if (x or y) else 0.0
    cos = max(min(dot / (nx * ny), 1.0), -1.0)
    return 1.0 - cos

def cosine_distance_vec(x: Optional[List[float]], y: Optional[List[float]]) -> float:
    if x is None or y is None:
        return 0.5  # neutral fallback
    if len(x) != len(y) or len(x) == 0:
        return 0.5
    dot = sum(a*b for a, b in zip(x, y))
    nx = sqrt(sum(a*a for a in x))
    ny = sqrt(sum(b*b for b in y))
    if nx == 0.0 or ny == 0.0:
        return 1.0
    cos = max(min(dot / (nx * ny), 1.0), -1.0)
    return 1.0 - cos


# =========================
# Constraint-shift scorer (E)
# =========================

def compute_idf(prior_peers: Iterable[Paper]) -> Dict[str, float]:
    peers = list(prior_peers)
    N = len(peers)
    df = Counter()
    for q in peers:
        for c in set(q.constraints):
            df[c] += 1
    idf: Dict[str, float] = {}
    for c, d in df.items():
        idf[c] = log((N + 1) / (d + 1)) + 1.0
    return idf

def to_idf_weight_map(constraints: Set[str], idf: Dict[str, float]) -> Dict[str, float]:
    return {c: idf.get(c, 0.0) for c in constraints}

def constraint_shift_score(
    paper: Paper,
    node_peers: Iterable[Paper],
    *,
    t: Optional[date] = None,
    mode: str = "hybrid",   # 'jaccard' | 'idf_cosine' | 'hybrid'
    alpha: float = 0.6,
    rare_bonus: float = 0.1
) -> float:
    if t is None:
        t = paper.pub_date

    prior_peers: List[Paper] = [q for q in node_peers if q.pub_date < t]
    if len(prior_peers) == 0:
        return 1.0 if paper.constraints else 0.75

    # modal prior (>= median DF)
    df = Counter()
    for q in prior_peers:
        df.update(set(q.constraints))
    dfs_sorted = sorted(df.values())
    median_df = dfs_sorted[len(dfs_sorted)//2] if dfs_sorted else 0
    modal_prior: Set[str] = {c for c, d in df.items() if d >= median_df and d > 0}

    jacc = jaccard_distance(paper.constraints, modal_prior)

    idf = compute_idf(prior_peers)
    wx = to_idf_weight_map(paper.constraints, idf)
    wy = to_idf_weight_map(modal_prior, idf)
    idf_cos = cosine_distance_weight_maps(wx, wy)

    if mode == "jaccard":
        base = jacc
    elif mode == "idf_cosine":
        base = idf_cos
    elif mode == "hybrid":
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0,1]")
        base = alpha * jacc + (1.0 - alpha) * idf_cos
    else:
        raise ValueError("mode must be 'jaccard' | 'idf_cosine' | 'hybrid'")

    if rare_bonus > 0.0 and paper.constraints:
        seen = set(df.keys())
        introduced = [c for c in paper.constraints if c not in seen]
        if introduced:
            frac_new = len(introduced) / max(1, len(paper.constraints))
            base += rare_bonus * frac_new

    return max(0.0, min(1.0, base))


# =========================
# Signals A–E (per node)
# =========================

def signal_A_lead(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy) -> float:
    peers = peers_in_node_before(nid, all_papers, tax, t)
    N = len(peers)
    # print(N, "peers")
    rank = 1 + sum(1 for p in peers if p.pub_date < q.pub_date)
    return 1.0 - (rank - 1) / (N + 1) if N >= 0 else 0.5

def signal_B_rarity(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy) -> float:
    parent = tax.nodes[nid].parent_id
    if parent is None:
        return 0.0
    counts = Counter()
    for child in tax.nodes[parent].children:
        c_peers = peers_in_node_before(child, all_papers, tax, t)
        rel_type = tax.nodes[child].relation_to_parent or "unspecified"
        counts[rel_type] += len(c_peers)
    total = sum(counts.values())
    if total == 0:
        return 1.0
    this_rel = tax.nodes[nid].relation_to_parent or "unspecified"
    return 1.0 - (counts[this_rel] / total)

def signal_C_sparsity(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy) -> float:
    parent = tax.nodes[nid].parent_id
    if parent is None:
        return 0.0
    k = 0
    for s in tax.nodes[parent].children:
        if peers_in_node_before(s, all_papers, tax, t):
            k += 1
    return 1.0 / (1 + k)

def signal_D_io_shift(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy) -> float:
    peers = peers_in_node_before(nid, all_papers, tax, t)
    if not peers:
        return 1.0
    # centroid of prior peers' embeddings
    dims = None
    acc: Optional[List[float]] = None
    count = 0
    for p in peers:
        if p.embedding_io is None:
            continue
        if dims is None:
            dims = len(p.embedding_io)
            acc = [0.0] * dims
        if len(p.embedding_io) == dims:
            for i, v in enumerate(p.embedding_io):
                acc[i] += v
            count += 1
    if count == 0 or acc is None:
        return 0.5  # no usable embeddings; neutral
    centroid = [v / count for v in acc]
    return cosine_distance_vec(q.embedding_io, centroid)

def signal_E_constraint_shift(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy) -> float:
    peers = peers_in_node_before(nid, all_papers, tax, t)
    return constraint_shift_score(q, peers, t=t, mode="hybrid", alpha=0.6, rare_bonus=0.1)

def signal_F_depth_increment(
    nid: str, t: date, kb_papers: List[Paper], problem_tax: Taxonomy, require_parent_prior: bool = True
) -> float:
    """
    1.0 if nid's subtree had no prior papers before t (first in this child),
    optionally requiring that the parent DID have prior papers (frontier pushing).
    Otherwise 0.0.
    """
    had_child_prior = len(peers_in_node_before(nid, kb_papers, problem_tax, t)) > 0
    if had_child_prior:
        return 0.0
    parent = problem_tax.nodes[nid].parent_id
    if not require_parent_prior or parent is None:
        return 1.0
    had_parent_prior = len(peers_in_node_before(parent, kb_papers, problem_tax, t)) > 0
    return 1.0 if had_parent_prior else 0.0

# =========================
# Per-node composite score
# =========================

def per_node_composite(q: Paper, nid: str, t: date, all_papers: Iterable[Paper], tax: Taxonomy,
                       wA=0.25, wB=0.15, wC=0.10, wD=0.20, wE=0.15, wF=0.15) -> float:
    A = signal_A_lead(q, nid, t, all_papers, tax)
    B = signal_B_rarity(q, nid, t, all_papers, tax)
    C = signal_C_sparsity(q, nid, t, all_papers, tax)
    D = signal_D_io_shift(q, nid, t, all_papers, tax)
    E = signal_E_constraint_shift(q, nid, t, all_papers, tax)
    F = signal_F_depth_increment(nid, t, all_papers, tax)
    return wA*A + wB*B + wC*C + wD*D + wE*E + wF*F


# =========================
# Aggregation (across nodes)
# =========================

def aggregate_marginal(q: Paper, node_scores: Dict[str, float], tax: Taxonomy) -> float:
    paths = all_paths_for_paper(q, tax)  # each path deepest -> root
    if not paths:
        return 0.0
    total = 0.0
    for path in paths:
        msum = 0.0
        child_score = None
        for i, n in enumerate(path):
            s = node_scores.get(n, 0.0)
            if i == 0:
                msum += s                   # leaf gets full credit
            else:
                msum += max(0.0, s - (child_score if child_score is not None else 0.0))
            child_score = s
        total += msum
    return total / len(paths)

def aggregate_depth_decay(q: Paper, node_scores: Dict[str, float], tax: Taxonomy, gamma: float = 0.7) -> float:
    if not node_scores:
        return 0.0
    dmax = max(tax.depth(n) for n in node_scores.keys())
    num = 0.0
    den = 0.0
    for n, s in node_scores.items():
        w = gamma ** (dmax - tax.depth(n))
        num += w * s
        den += w
    return num / den if den else 0.0

def aggregate_softmax(node_scores: Dict[str, float], tau: float = 0.15) -> float:
    if not node_scores:
        return 0.0
    exps = [exp(s / max(1e-6, tau)) for s in node_scores.values()]
    Z = sum(exps)
    weights = [e / Z for e in exps]
    return sum(w * s for w, s in zip(weights, node_scores.values()))


# =========================
# Main driver
# =========================

def novelty_for_paper(q: Paper, all_papers: Iterable[Paper], tax: Taxonomy,
                      aggregator: str = "marginal") -> Tuple[float, Dict[str, float]]:
    t = q.pub_date
    nodes = nodes_for_paper(q, tax)
    node_scores = {n: per_node_composite(q, n, t, all_papers, tax) for n in nodes}

    if aggregator == "marginal":
        final = aggregate_marginal(q, node_scores, tax)
    elif aggregator == "decay":
        final = aggregate_depth_decay(q, node_scores, tax, gamma=0.7)
    elif aggregator == "softmax":
        final = aggregate_softmax(node_scores, tau=0.15)
    else:
        raise ValueError("aggregator must be 'marginal' | 'decay' | 'softmax'")

    return final, node_scores


def run_pipeline(
    json_path: str,
    pub_date_map: Dict[str, str],
    target_pid: str,
    aggregator: str = "marginal",
    scope_node_id: Optional[str] = None,
):
    # 1) load taxonomy
    tax, tax_json = load_taxonomy(json_path)

    # 2) map papers → leaves
    paper_to_leaves = map_papers_to_leaves(tax_json, tax)

    if scope_node_id is not None:
        if scope_node_id not in tax.nodes:
            raise ValueError(f"Scope node_id '{scope_node_id}' not found in taxonomy")
        allowed_nodes = tax.subtree_nodes(scope_node_id)
        scoped_map: Dict[str, Set[str]] = {}
        for pid, leaves in paper_to_leaves.items():
            scoped_leaves = leaves & allowed_nodes
            if scoped_leaves:
                scoped_map[pid] = scoped_leaves
        paper_to_leaves = scoped_map
        if target_pid not in paper_to_leaves:
            print(f"Target {target_pid} not found within scope rooted at '{scope_node_id}'")
            return 0, 0
            # raise ValueError(
            #     f"Target {target_pid} not found within scope rooted at '{scope_node_id}'"
            # )
        tax = tax.extract_subtaxonomy(scope_node_id)

    # 3) build Paper objects
    all_papers = build_papers(pub_date_map, paper_to_leaves)

    # 4) run novelty scoring
    lookup = {p.paper_id: p for p in all_papers}
    target = lookup.get(target_pid)
    if not target:
        raise ValueError(f"Target {target_pid} not found or missing pub_date")
    final, breakdown = novelty_for_paper(target, all_papers, tax, aggregator=aggregator)
    # print("FINAL novelty:", round(final, 3))
    # for n, s in sorted(breakdown.items(), key=lambda kv: tax.depth(kv[0]), reverse=True):
    #     print(f"  {n:>30s} (depth {tax.depth(n)}): {s:.3f}")
    return final, breakdown
