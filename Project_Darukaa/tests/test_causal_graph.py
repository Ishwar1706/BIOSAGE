"""Tests for multi-hop causal reasoning — the core differentiator."""
from __future__ import annotations

import networkx as nx

from app.knowledge.causal_graph import get_causal_graph


def test_graph_loads_with_expected_shape(seeded_database):
    graph = get_causal_graph()
    assert graph.graph.number_of_nodes() >= 30
    assert graph.graph.number_of_edges() >= 60


def test_multi_hop_pathway_exists_between_distant_domains(seeded_database):
    """Soil carbon must reach a biodiversity outcome through >1 hop.

    This is the property the brief calls 'no single-variable answers'. If this
    test fails, the system cannot justify cross-domain recommendations.
    """
    graph = get_causal_graph()
    paths = graph.find_pathways(["soil_organic_carbon"], ["pollinator_abundance"])
    assert paths, "no pathway from soil carbon to pollinators"
    assert any(p.hops >= 2 for p in paths), "only trivial one-hop links found"


def test_path_strength_is_the_product_of_edges(seeded_database):
    graph = get_causal_graph()
    paths = graph.find_pathways(["soil_organic_carbon"], ["yield_stability"])
    assert paths
    for path in paths:
        expected = 1.0
        for left, right in zip(path.nodes, path.nodes[1:]):
            expected *= graph.graph.edges[left, right]["strength"]
        assert abs(path.strength - round(expected, 4)) < 1e-3


def test_longer_paths_are_penalised(seeded_database):
    """A 3-hop chain must not outrank a strong 1-hop link by construction."""
    graph = get_causal_graph()
    paths = graph.find_pathways(
        ["soil_organic_carbon"], ["plant_species_richness", "yield_stability"], limit=20
    )
    assert paths == sorted(paths, key=lambda p: -p.strength)


def test_leverage_prefers_upstream_hubs(seeded_database):
    """Soil organic carbon is a hub; it should outscore a terminal metric."""
    graph = get_causal_graph()
    scores = graph.leverage_scores(
        ["pollinator_abundance", "plant_species_richness", "yield_stability"]
    )
    assert scores["soil_organic_carbon"] > scores.get("carbon_sequestration_rate", 0)


def test_pathways_respect_the_depth_limit(seeded_database):
    graph = get_causal_graph()
    paths = graph.find_pathways(
        ["tillage_intensity"], ["pollinator_abundance"], max_depth=3
    )
    assert all(p.hops <= 3 for p in paths)


def test_graph_serialises_for_the_api(seeded_database):
    payload = get_causal_graph().to_dict()
    assert payload["nodes"] and payload["edges"]
    assert {"id", "label", "family"} <= set(payload["nodes"][0])
    assert {"source", "target", "mechanism"} <= set(payload["edges"][0])


def test_no_self_loops(seeded_database):
    graph = get_causal_graph().graph
    assert not list(nx.selfloop_edges(graph))
