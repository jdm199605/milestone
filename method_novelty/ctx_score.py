from __future__ import annotations
from dataclasses import dataclass
from typing import List, Set, Tuple, Optional, Any
from datetime import date
import math

from src.problem_novelty.data_structure import Taxonomy as ProblemTaxonomy
from src.problem_novelty.utility_function import get_prob_paper_and_tax
from src.method_novelty.utility_function import get_method_paper_and_tax
from src.method_novelty.data_structure import MethodTaxonomy, PaperLeaves


def _cosine(u: Optional[List[float]], v: Optional[List[float]]) -> float:
    if not u or not v or len(u) != len(v):
        return 0.0
    dot = sum(a*b for a, b in zip(u, v))
    nu = math.sqrt(sum(a*a for a in u)) or 1.0
    nv = math.sqrt(sum(b*b for b in v)) or 1.0
    return dot / (nu * nv)

def _years_between(late: date, early: date) -> float:
    return max(0.0, (late - early).days) / 365.25

def _time_decay(delta_years: float, half_life_years: float) -> float:
    if half_life_years <= 0:
        return 1.0
    return 2.0 ** (-delta_years / half_life_years)

def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


# ========================================
# Method “family” (coarsening) helper
# ========================================
def _method_family_set(leaves: Set[str], meth_tax: MethodTaxonomy, hops: int) -> Set[str]:
    fam = set()
    for leaf in leaves:
        fam.add(leaf)
        cur = leaf
        for _ in range(hops):
            parent = meth_tax.nodes[cur].parent_id
            if not parent:
                break
            fam.add(parent)
            cur = parent
    return fam


# ========================================
# Problem-space distances & hybrid kernel
# ========================================
def _min_problem_path_dist(A: Set[str], B: Set[str], prob_tax: ProblemTaxonomy) -> Optional[int]:
    if not A or not B:
        return None
    best = 10**9
    for a in A:
        for b in B:
            d = prob_tax.path_distance(a, b)  # must exist in your Problem taxonomy class
            if d < best:
                best = d
    return None if best == 10**9 else best

def _problem_kernel(q: Any, p: Any, prob_tax: ProblemTaxonomy, alpha_embed_vs_tax: float, beta_tax: float) -> float:
    """
    Similarity in the PROBLEM space (not method):
        k = (cosine(embedding_problem)^alpha) * (exp(-beta * path_dist)^(1-alpha))
    If embeddings are missing or alpha=0, it reduces to taxonomy distance term only.
    """
    a = float(alpha_embed_vs_tax)
    s_emb = 0.0
    if a > 0.0:
        s_emb = _cosine(getattr(q, "embedding_problem", None),
                        getattr(p, "embedding_problem", None))
        # If missing or zero, drop the embedding term
        if s_emb == 0.0:
            a = 0.0

    d = _min_problem_path_dist(
        getattr(q, "problem_assigned_leaves", set()),
        getattr(p, "problem_assigned_leaves", set()),
        prob_tax
    )
    if d is None:
        return 0.0

    s_tax = math.exp(-float(beta_tax) * float(d))
    return (s_emb ** a) * (s_tax ** (1.0 - a))


# ========================================
# Core components (exact / similar context)
# ========================================
def exact_context_method_rarity(
    p,
    kb_papers,
    prob_tax,
    meth_tax,
    *,
    half_life_years: float = 6.0,
    laplace_k: float = 1.0,
    family_hops: int = 0   # <-- SAME PROBLEM: strict leaf-level comparison
) -> float:
    t = p.pub_date
    P_nodes = getattr(p, "problem_assigned_leaves", set())
    Fp = _method_family_set(getattr(p, "method_assigned_leaves", set()), meth_tax, family_hops)

    peers = [q for q in kb_papers
             if q.pub_date < t and getattr(q, "problem_assigned_leaves", set()) & P_nodes]

    if not peers:
        return 1.0

    num = 0.0
    den = 0.0
    for q in peers:
        w = _time_decay(_years_between(t, q.pub_date), half_life_years)
        den += w
        Fq = _method_family_set(getattr(q, "method_assigned_leaves", set()), meth_tax, family_hops)
        if Fq & Fp:
            num += w

    novelty = 1.0 - (num + laplace_k) / (den + 2.0 * laplace_k)
    return _clamp01(novelty)



def similar_context_method_rarity(
    p,
    kb_papers,
    prob_tax,
    meth_tax,
    *,
    alpha_embed_vs_tax: float = 0.7,
    beta_tax: float = 0.6,
    half_life_years: float = 6.0,
    tau_quantile: float = 0.40,
    tau_floor: float = 0.20,
    laplace_k: float = 1.0,
    family_hops: int = 1   # <-- SIMILAR PROBLEMS: coarsen to parent family for stability
) -> float:
    t = p.pub_date
    Fp = _method_family_set(getattr(p, "method_assigned_leaves", set()), meth_tax, family_hops)

    cand = []
    weights = []
    for q in kb_papers:
        if q.pub_date >= t:
            continue
        k_prob = _problem_kernel(q, p, prob_tax, alpha_embed_vs_tax, beta_tax)
        if k_prob <= 0.0:
            continue
        w = k_prob * _time_decay(_years_between(t, q.pub_date), half_life_years)
        if w > 0.0:
            cand.append((q, w))
            weights.append(w)

    if not cand:
        return 1.0

    weights.sort()
    cut_idx = int(len(weights) * tau_quantile)
    tau = max(tau_floor, weights[cut_idx])
    neigh = [(q, w) for (q, w) in cand if w >= tau]
    if not neigh:
        return 1.0

    denom = sum(w for _, w in neigh)
    num = 0.0
    for q, w in neigh:
        Fq = _method_family_set(getattr(q, "method_assigned_leaves", set()), meth_tax, family_hops)
        if Fq & Fp:
            num += w

    novelty = 1.0 - (num + laplace_k) / (denom + 2.0 * laplace_k)
    return _clamp01(novelty)


# ========================================
# Final blended score (public entry point)
# ========================================
def contextual_method_novelty_conditioned_on_problem(
    p: Any,
    kb_papers: List[Any],
    prob_tax: ProblemTaxonomy,
    meth_tax: MethodTaxonomy,
    *,
    lambda_exact: float = 0.7,
    alpha_embed_vs_tax: float = 0.0,
    beta_tax: float = 0.6,
    half_life_years: float = 6.0,
    tau_quantile: float = 0.40,
    tau_floor: float = 0.20,
    laplace_k: float = 1.0,
    family_hops: int = 1
) -> Tuple[float, dict]:
    """
    FINAL = lambda_exact * S_exact_same_problem + (1 - lambda_exact) * S_similar_problems

    This function is designed to work with your existing classes without changes to:
      - problem_novelty.py
      - method_novelty.py
      - com_prob_nov_entry.py
    """
    S_exact = exact_context_method_rarity(
        p, kb_papers, prob_tax, meth_tax,
        half_life_years=half_life_years,
        laplace_k=laplace_k,
        family_hops=0
    )
    S_sim = similar_context_method_rarity(
        p, kb_papers, prob_tax, meth_tax,
        alpha_embed_vs_tax=alpha_embed_vs_tax,
        beta_tax=beta_tax,
        half_life_years=half_life_years,
        tau_quantile=tau_quantile,
        tau_floor=tau_floor,
        laplace_k=laplace_k,
        family_hops=family_hops
    )
    final = _clamp01(lambda_exact * S_exact + (1.0 - lambda_exact) * S_sim)
    breakdown = {
        "novelty_exact_same_problem": S_exact,
        "novelty_similar_problems": S_sim,
        "lambda_exact": lambda_exact,
        "alpha_embed_vs_tax": alpha_embed_vs_tax,
        "beta_tax": beta_tax,
        "half_life_years": half_life_years,
        "tau_quantile": tau_quantile,
        "tau_floor": tau_floor,
        "laplace_k": laplace_k,
        "family_hops": family_hops
    }
    return final, breakdown


     
def context_entry(prob_json_path, method_json_path, pub_date, target_id):
    
    lookup_prob, prob_tax = get_prob_paper_and_tax(prob_json_path, pub_date)
    lookup_method, method_tax = get_method_paper_and_tax(method_json_path, pub_date)
    
    kb_papers: List[PaperLeaves] = []
    for paper_id in lookup_prob.keys():
        kb_papers.append(PaperLeaves(
            paper_id= paper_id,
            pub_date = lookup_prob[paper_id].pub_date,
            method_assigned_leaves = lookup_method[paper_id].method_assigned_leaves,
            problem_assigned_leaves = lookup_prob[paper_id].assigned_leaves
        ))
    
    lookup = {p.paper_id: p for p in kb_papers}
    
    S_con, _ =  contextual_method_novelty_conditioned_on_problem(lookup[target_id], kb_papers, prob_tax, method_tax)
    return S_con
    