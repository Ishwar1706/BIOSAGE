"""
Causal reasoning over the metric graph.

This module is the heart of the "no single-variable answers" requirement. The
graph is loaded from `metric_relations` into a networkx DiGraph, and multi-hop
path search produces the causal chains that justify each recommendation.

Two things it computes:

  * find_pathways()   — all bounded simple paths from a set of source metrics to
                        a set of goal metrics, ranked by the product of edge
                        strengths.
  * leverage_scores() — for each metric, how much total downstream influence it
                        has on the user's goals. This is what makes
                        recommendations non-obvious: the highest-leverage metric
                        is frequently two or three hops upstream of the problem
                        the user actually reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import networkx as nx

from app.config import settings
from app.db import session_scope
from app.models import Metric, MetricRelation


@dataclass
class Pathway:
    """One multi-hop causal chain."""

    nodes: list[str]
    edges: list[dict] = field(default_factory=list)
    strength: float = 0.0
    lag_months: int = 0

    @property
    def hops(self) -> int:
        return len(self.nodes) - 1

    def explain(self, display: dict[str, str]) -> str:
        """Render the chain as an arrow diagram for the UI and the prompt."""
        parts = []
        for edge in self.edges:
            arrow = "↑" if edge["direction"] == "increases" else "↓"
            parts.append(
                f"{display.get(edge['source'], edge['source'])} —{arrow}→ "
                f"{display.get(edge['target'], edge['target'])}"
            )
        return "  ⇒  ".join(parts)


class CausalGraph:
    """In-memory view of the causal DAG, built once per process."""

    def __init__(self, graph: nx.DiGraph, display: dict[str, str], family: dict[str, str]):
        self.graph = graph
        self.display = display
        self.family = family

    # -- construction -------------------------------------------------------
    @classmethod
    def load(cls) -> "CausalGraph":
        graph = nx.DiGraph()
        display: dict[str, str] = {}
        family: dict[str, str] = {}
        with session_scope() as session:
            for metric in session.query(Metric).all():
                graph.add_node(metric.key, family=metric.family)
                display[metric.key] = metric.display_name
                family[metric.key] = metric.family
            for rel in session.query(MetricRelation).all():
                graph.add_edge(
                    rel.source_key,
                    rel.target_key,
                    id=rel.id,
                    direction=rel.direction,
                    strength=rel.strength,
                    lag_months=rel.lag_months,
                    mechanism=rel.mechanism,
                    confidence=rel.confidence,
                )
        return cls(graph, display, family)

    # -- queries ------------------------------------------------------------
    def find_pathways(
        self,
        sources: list[str],
        targets: list[str],
        max_depth: int | None = None,
        min_strength: float | None = None,
        limit: int = 12,
    ) -> list[Pathway]:
        """Return ranked causal chains from any source metric to any target.

        Path strength is the product of edge strengths, so long weak chains are
        naturally penalised relative to short strong ones.  `min_strength`
        prunes chains that are too attenuated to be worth asserting.
        """
        max_depth = max_depth or settings.max_causal_depth
        min_strength = (
            settings.min_path_strength if min_strength is None else min_strength
        )
        found: list[Pathway] = []

        for source in sources:
            if source not in self.graph:
                continue
            for target in targets:
                if target not in self.graph or source == target:
                    continue
                try:
                    walks = nx.all_simple_paths(
                        self.graph, source, target, cutoff=max_depth
                    )
                except nx.NetworkXNoPath:  # pragma: no cover
                    continue
                for nodes in walks:
                    pathway = self._build(nodes)
                    if pathway.strength >= min_strength:
                        found.append(pathway)

        # Deduplicate by node sequence, keep the strongest chains.
        unique: dict[tuple[str, ...], Pathway] = {}
        for pathway in found:
            key = tuple(pathway.nodes)
            if key not in unique or pathway.strength > unique[key].strength:
                unique[key] = pathway
        ranked = sorted(unique.values(), key=lambda p: -p.strength)
        return ranked[:limit]

    def _build(self, nodes: list[str]) -> Pathway:
        """Turn a node sequence into a Pathway with cumulative strength."""
        edges, strength, lag = [], 1.0, 0
        for left, right in zip(nodes, nodes[1:]):
            data = self.graph.edges[left, right]
            edges.append(
                {
                    "source": left,
                    "target": right,
                    "direction": data["direction"],
                    "strength": data["strength"],
                    "mechanism": data["mechanism"],
                    "relation_id": data["id"],
                }
            )
            strength *= data["strength"]
            lag += data["lag_months"]
        return Pathway(nodes=nodes, edges=edges, strength=round(strength, 4), lag_months=lag)

    def leverage_scores(
        self, goals: list[str], max_depth: int | None = None
    ) -> dict[str, float]:
        """Total downstream influence of each metric on the goal set.

        Computed as the sum, over goals, of the strongest path strength from
        the metric to that goal.  A metric that reaches three goals via strong
        paths scores far higher than one that reaches a single goal directly —
        which is exactly the "leverage point" intuition, made computable.
        """
        max_depth = max_depth or settings.max_causal_depth
        scores: dict[str, float] = {}
        for node in self.graph.nodes:
            total = 0.0
            for goal in goals:
                if node == goal:
                    total += 1.0
                    continue
                paths = self.find_pathways([node], [goal], max_depth=max_depth, limit=1)
                if paths:
                    total += paths[0].strength
            if total > 0:
                scores[node] = round(total, 4)
        return dict(sorted(scores.items(), key=lambda kv: -kv[1]))

    def downstream(self, metric: str, max_depth: int = 3) -> set[str]:
        """All metrics reachable from `metric` within `max_depth` hops."""
        if metric not in self.graph:
            return set()
        return set(nx.single_source_shortest_path_length(self.graph, metric, cutoff=max_depth)) - {
            metric
        }

    def to_dict(self) -> dict:
        """Serialise for the /kb/graph endpoint and the UI visualisation."""
        return {
            "nodes": [
                {"id": n, "label": self.display.get(n, n), "family": self.family.get(n, "")}
                for n in self.graph.nodes
            ],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    "direction": d["direction"],
                    "strength": d["strength"],
                    "mechanism": d["mechanism"],
                }
                for u, v, d in self.graph.edges(data=True)
            ],
        }


@lru_cache(maxsize=1)
def get_causal_graph() -> CausalGraph:
    """Process-wide cached graph. Call `get_causal_graph.cache_clear()` after reseeding."""
    return CausalGraph.load()
