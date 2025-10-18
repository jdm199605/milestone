from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from collections import Counter
from functools import lru_cache
from math import log, sqrt, exp
from typing import Dict, List, Set, Iterable, Optional, Tuple
from collections import defaultdict
import json

@dataclass(frozen=True)
class Paper:
    paper_id: str
    pub_date: date
    assigned_leaves: Set[str]            # leaf node_ids (one or many)
    constraints: Set[str]                # normalized constraint tags
    embedding_io: Optional[List[float]] = None  # I/O embedding vector, or None
    # input: str
    # output: str
    # description: str

@dataclass
class Node:
    node_id: str
    input: str
    output: str
    description: str
    parent_id: Optional[str]
    children: List[str]
    relation_to_parent: Optional[str] = None # e.g., 'objective-variant-of', 'modality-specific-of', ...
    embedding_io: Optional[List[float]] = None# there are different ways to compute one node's embedding based on the input, output, description
    # or based on the mean embedding of the all the nodes under the current node.
    # this is used for routning new papers or we can use LLM to route

class Taxonomy:
    def __init__(self, nodes: Dict[str, Node]):
        self.nodes = nodes
        self._ancestors_cache: Dict[str, List[str]] = {}
        self._subtree_cache: Dict[str, Set[str]] = {}

    def ancestors(self, node_id: str) -> List[str]:
        if node_id in self._ancestors_cache:
            return self._ancestors_cache[node_id]
        path: List[str] = []
        cur = self.nodes[node_id]
        while cur.parent_id is not None:
            path.append(cur.parent_id)
            cur = self.nodes[cur.parent_id]
        self._ancestors_cache[node_id] = path
        return path  # child->root order, excluding self

    def depth(self, node_id: str) -> int:
        return len(self.ancestors(node_id))

    def subtree_nodes(self, node_id: str) -> Set[str]:
        if node_id in self._subtree_cache:
            return self._subtree_cache[node_id]
        out = {node_id}
        for c in self.nodes[node_id].children:
            out |= self.subtree_nodes(c)
        self._subtree_cache[node_id] = out
        return out

    def extract_subtaxonomy(self, root_id: str) -> "Taxonomy":
        if root_id not in self.nodes:
            raise KeyError(f"Unknown node_id '{root_id}'")

        allowed = self.subtree_nodes(root_id)
        new_nodes: Dict[str, Node] = {}

        for node_id in allowed:
            orig = self.nodes[node_id]
            parent_id = orig.parent_id if orig.parent_id in allowed else None
            children = [c for c in orig.children if c in allowed]
            relation = orig.relation_to_parent if parent_id is not None else None
            new_nodes[node_id] = Node(
                node_id=orig.node_id,
                input=orig.input,
                output=orig.output,
                description=orig.description,
                parent_id=parent_id,
                children=children,
                relation_to_parent=relation,
                embedding_io=orig.embedding_io
            )

        return Taxonomy(new_nodes)

    def get_input_output_description(self, node_id):
        node = self.nodes[node_id]
        return node.input, node.output, node.description
    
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
