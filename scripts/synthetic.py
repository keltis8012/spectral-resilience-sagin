# -*- coding: utf-8 -*-
"""synthetic.py -- the synthetic graph families used for controlled checks.

Eight families are used in the paper (complete, cycle, grid, star,
Barabasi-Albert, Erdos-Renyi, two disjoint triangles 2K3, six-cycle C6).  The
canonical suite below fixes one instance per family so that every figure can be
reproduced from the same data file; a separate list supplies the N = 5..24
instances used for the exact-profile / bracket check (T6).
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config  # noqa: E402


def _edges_from_nx(G):
    import networkx as nx
    G = nx.convert_node_labels_to_integers(G)
    return np.array(sorted(tuple(sorted(e)) for e in G.edges()), dtype=np.int32)


def _relabel_grid(m, n):
    import networkx as nx
    G = nx.grid_2d_graph(m, n)
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    return _edges_from_nx(G)


def make_complete(n):
    import networkx as nx
    return _edges_from_nx(nx.complete_graph(n))


def make_cycle(n):
    import networkx as nx
    return _edges_from_nx(nx.cycle_graph(n))


def make_grid(m, n):
    return _relabel_grid(m, n)


def make_star(n):
    import networkx as nx
    return _edges_from_nx(nx.star_graph(n - 1))


def make_ba(n, m=2, seed=config.SEED):
    import networkx as nx
    return _edges_from_nx(nx.barabasi_albert_graph(n, m, seed=seed))


def make_er(n, p, seed=config.SEED):
    """Erdos-Renyi G(n,p); the largest component is kept if disconnected."""
    import networkx as nx
    for attempt in range(100):
        G = nx.gnp_random_graph(n, p, seed=seed + attempt)
        if nx.is_connected(G):
            return _edges_from_nx(G), n
    # fall back to the largest component (recorded in the instance metadata)
    G = nx.gnp_random_graph(n, p, seed=seed)
    lcc = max(nx.connected_components(G), key=len)
    H = G.subgraph(lcc)
    return _edges_from_nx(H), H.number_of_nodes()


def make_two_triangles():
    import networkx as nx
    G = nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3))
    return _edges_from_nx(G)


def make_ring_chords(n, n_chords=6, seed=config.SEED):
    """Cycle plus chords: a sparse, highly symmetric mesh (the tie-rich case)."""
    import networkx as nx
    G = nx.cycle_graph(n)
    rng = np.random.default_rng(seed)
    added = 0
    while added < n_chords:
        a, b = sorted(int(x) for x in rng.choice(n, size=2, replace=False))
        if b - a > 1 and not G.has_edge(a, b):
            G.add_edge(a, b)
            added += 1
    return _edges_from_nx(G)


def canonical_suite():
    """One instance per family -- the eight synthetic graphs of the paper."""
    specs = [
        ("complete", "complete K12", 12, make_complete(12)),
        ("cycle", "cycle C12", 12, make_cycle(12)),
        ("grid", "grid 4x4", 16, make_grid(4, 4)),
        ("star", "star K1,11", 12, make_star(12)),
        ("ba", "Barabasi-Albert 16, m=2", 16, make_ba(16, 2)),
        ("ER", "Erdos-Renyi 16, p=0.30", 16, make_er(16, 0.30)[0]),
        ("2K3", "two triangles 2K3", 6, make_two_triangles()),
        ("C6", "six-cycle C6", 6, make_cycle(6)),
    ]
    out = []
    for key, label, n, edges in specs:
        if key == "ER":
            edges, n = make_er(16, 0.30)
        # star/grid builder signatures differ
        out.append(dict(key=key, label=label, n=int(n), edges=np.asarray(edges, dtype=np.int32)))
    return out


def exact_check_suite():
    """Connected instances spanning N = 5..22 for the exact-vs-bracket check."""
    specs = [
        ("K5", 5, make_complete(5)),
        ("P5", 5, np.array([[i, i + 1] for i in range(4)], dtype=np.int32)),
        ("C6", 6, make_cycle(6)),
        ("K8", 8, make_complete(8)),
        ("grid3x3", 9, make_grid(3, 3)),
        ("star9", 10, make_star(10)),
        ("path10", 10, np.array([[i, i + 1] for i in range(9)], dtype=np.int32)),
        ("ba12", 12, make_ba(12, 2)),
        ("er12", 12, make_er(12, 0.35)[0]),
        ("C14", 14, make_cycle(14)),
        ("grid4x4", 16, make_grid(4, 4)),
        ("ba16", 16, make_ba(16, 2)),
        ("ring_chords_18", 18, make_ring_chords(18, 6)),
        ("er20", 20, make_er(20, 0.22)[0]),
        ("ring_chords_22", 22, make_ring_chords(22, 6)),
    ]
    out = []
    for key, n, edges in specs:
        n_edges = np.asarray(edges, dtype=np.int32)
        out.append(dict(key=key, n=int(n), edges=n_edges))
    return out
