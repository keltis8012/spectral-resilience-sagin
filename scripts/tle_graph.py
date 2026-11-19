# -*- coding: utf-8 -*-
"""tle_graph.py -- TLE loading, SGP4 propagation and ISL graph construction.

All graphs in the paper are built the same way: read a TLE snapshot, propagate
every satellite to a fixed epoch with SGP4, connect pairs closer than a
constellation-specific range, and (for the calibrated regime) calibrate that
range so that the giant component covers >= 99% of the nodes.

Every function is independent of the legacy pipeline; the legacy code was only
read to recover the numerical conventions (thresholds, node caps, epoch).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sgp4.api import Satrec
from sgp4.conveniences import jday

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config  # noqa: E402


# --------------------------------------------------------------- TLE parsing
def load_tle(path, limit=None, inc_range=None):
    """Parse a TLE file into a list of dicts {name, l1, l2, inc}.

    Robust to two- and three-line entries: a satellite is recorded whenever a
    line starting with '1 ' is immediately followed by a line starting with
    '2 '.  inc_range = (lo, hi) filters on inclination in degrees (used for
    the 53-degree Starlink shell); limit keeps a deterministic prefix.
    """
    path = str(path)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = [ln.rstrip() for ln in fh if ln.strip()]
    sats = []
    i = 0
    while i < len(lines) - 1:
        l1, l2 = lines[i], lines[i + 1]
        if l1.startswith("1 ") and l2.startswith("2 "):
            name = lines[i - 1].strip() if i > 0 and not lines[i - 1].startswith(("1 ", "2 ")) else ""
            try:
                inc = float(l2[8:16])
            except ValueError:
                i += 1
                continue
            if inc_range is not None and not (inc_range[0] <= inc < inc_range[1]):
                i += 2
                continue
            sats.append({"name": name, "l1": l1, "l2": l2, "inc": inc})
            if limit is not None and len(sats) >= limit:
                break
            i += 2
        else:
            i += 1
    return sats


def tle_path(name):
    return config.TLE_DIR / f"{name}.tle"


def constellation_sats(name, regime="survey"):
    """Load a constellation snapshot with the protocol's deterministic cap."""
    limit = config.SAMPLE_LIMIT.get(name) if regime == "survey" else None
    return load_tle(tle_path(name), limit=limit)


def orbital_period_min(sats):
    """Orbital period in minutes from the first TLE's mean motion (rev/day)."""
    l2 = sats[0]["l2"]
    n_rev_day = float(l2[52:63])
    return 1440.0 / n_rev_day, n_rev_day


# -------------------------------------------------------------- propagation
def make_satrecs(sats):
    return [Satrec.twoline2rv(s["l1"], s["l2"]) for s in sats]


def propagate_at(recs, when=None):
    """SGP4-propagate every satellite to a given epoch.

    Returns (pos (n,3) float64, ok (n,) bool).  Failed propagations are NaN
    and flagged False; they are dropped before any graph is built.
    """
    when = config.RESEARCH_EPOCH if when is None else when
    jd, fr = jday(when.year, when.month, when.day, when.hour, when.minute,
                  when.second + when.microsecond * 1e-6)
    pos = np.full((len(recs), 3), np.nan)
    ok = np.zeros(len(recs), dtype=bool)
    for k, rec in enumerate(recs):
        e, r, _v = rec.sgp4(jd, fr)
        if e == 0:
            pos[k] = r
            ok[k] = True
    return pos, ok


# --------------------------------------------------------------- distances
def pairwise_distances(pos):
    """Condensed vector of pairwise Euclidean distances (km), i<j order."""
    from scipy.spatial.distance import pdist
    return pdist(np.asarray(pos, dtype=np.float64))


def edges_below(n, dvec, thr):
    """Edge list (m,2 int32) for pairs with distance <= thr."""
    dvec = np.asarray(dvec)
    ii, jj = np.triu_indices(n, 1)
    mask = dvec <= float(thr)
    return np.column_stack([ii[mask], jj[mask]]).astype(np.int32)


# ------------------------------------------------- connectivity primitives
def component_labels(n, edges):
    """Connected-component labels (length n) via scipy.sparse.csgraph."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0
    if len(edges) == 0:
        return np.arange(n, dtype=np.int32), n
    e = np.asarray(edges, dtype=np.int64)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    data = np.ones(rows.size, dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    ncomp, labels = connected_components(adj, directed=False, return_labels=True)
    return labels.astype(np.int32), int(ncomp)


def graph_stats(n, edges):
    """N, E, number of components, GCC size and GCC fraction."""
    if n == 0:
        return dict(n=0, edges=0, ncomp=0, gcc=0, gcc_frac=0.0)
    labels, ncomp = component_labels(n, edges)
    sizes = np.bincount(labels)
    gcc = int(sizes.max()) if sizes.size else 0
    return dict(n=int(n), edges=int(len(edges)), ncomp=int(ncomp),
                gcc=gcc, gcc_frac=float(gcc / n))


def graph_nx(n, edges):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((int(a), int(b)) for a, b in edges)
    return G


# -------------------------------------------------------- threshold calib
def calibrate_threshold(n, dvec, gcc_floor=0.99):
    """Minimal distance threshold with GCC/N >= gcc_floor (edge rule d <= thr).

    Returns (threshold, achieved_gcc_frac).  Binary search over the sorted
    unique distances; the GCC fraction is monotone in the threshold.
    """
    dvec = np.asarray(dvec, dtype=np.float64)
    if n < 2 or dvec.size == 0:
        return 0.0, (1.0 if n <= 1 else 0.0)
    vals = np.unique(dvec)
    lo, hi = 0, vals.size - 1
    while lo < hi:
        mid = (lo + hi) // 2
        thr = float(vals[mid])
        st = graph_stats(n, edges_below(n, dvec, thr))
        if st["gcc_frac"] >= gcc_floor - 1e-12:
            hi = mid
        else:
            lo = mid + 1
    best = float(vals[lo])
    st = graph_stats(n, edges_below(n, dvec, best))
    return best, st["gcc_frac"]


def connectivity_threshold(n, dvec):
    """Smallest distance threshold at which the graph is strictly connected.

    This is the bottleneck edge of a minimum spanning tree on the complete
    distance graph (the minimax path value), i.e. the threshold at which the
    last isolated component joins.  Used to repair the two calibrated
    thresholds at which the 99% GCC criterion still leaves a residual
    component (oneweb, telesat).
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import squareform
    if n < 2 or dvec.size == 0:
        return 0.0
    D = squareform(np.asarray(dvec, dtype=np.float64))
    D = np.where(D > 0, D, 1e-9)
    mst = minimum_spanning_tree(csr_matrix(D))
    return float(mst.max())


# ------------------------------------------------------------- high level
def snapshot(sats, when=None, link_km=None, calib_floor=None):
    """Build one graph snapshot from a satellite list.

    Exactly one of link_km (fixed range) and calib_floor (calibrated range)
    must be given.  Returns a dict with positions, edge list, the threshold
    used and graph statistics.
    """
    if (link_km is None) == (calib_floor is None):
        raise ValueError("give exactly one of link_km / calib_floor")
    recs = make_satrecs(sats)
    pos, ok = propagate_at(recs, when)
    pos = pos[ok]
    n = pos.shape[0]
    dvec = pairwise_distances(pos) if n >= 2 else np.zeros(0)
    if calib_floor is not None:
        thr, achieved = calibrate_threshold(n, dvec, gcc_floor=calib_floor)
    else:
        thr, achieved = float(link_km), None
    edges = edges_below(n, dvec, thr) if n >= 2 else np.zeros((0, 2), np.int32)
    st = graph_stats(n, edges)
    st.update(threshold_km=float(thr), calib_floor=calib_floor,
              threshold_source=("calibrated" if calib_floor is not None else "nominal"),
              n_propagated=int(ok.sum()), n_input=len(sats),
              epoch=config.EPOCH_STR)
    if achieved is not None:
        st["calib_achieved_gcc_frac"] = float(achieved)
    return dict(pos=pos.astype(np.float32), edges=edges,
                sat_names=[s["name"] for s, keep in zip(sats, ok) if keep],
                distance_vector=dvec.astype(np.float32), stats=st)


def load_positions(sats):
    """Positions at the fixed research epoch, dropped failed propagations."""
    recs = make_satrecs(sats)
    pos, ok = propagate_at(recs)
    return pos[ok], [s["name"] for s, k in zip(sats, ok) if k], ok


def nearest_pairs_tree(pos, radius_km):
    """Edges via a KD-tree (used for very large node sets, N > 3000)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(pos, dtype=np.float64))
    pairs = tree.query_pairs(radius_km, output_type="ndarray")
    return np.asarray(pairs, dtype=np.int32)
