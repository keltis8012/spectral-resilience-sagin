# -*- coding: utf-8 -*-
"""Three-layer SAGIN instances and the service-level capacity functional.

Layers: space (LEO satellites), air (UAV relays), ground (gateway stations).
Link model: range-limited links with distance-decreasing capacity
    cap_e = round(1000 * max(0, 1 - d_e / (2 t_c)))
so that a link at the range limit carries the minimum unit of capacity.

Service functional Phi_dem(H) = sum_j min(d_j, x_j), where x is the
max-min fair rate vector obtained by progressive filling (bottleneck
algorithm) along shortest-path routes.  The route-agnostic aggregate
sum_j min(d_j, maxflow_j) is reported alongside as an upper bound (proxy).
"""
import os
import sys
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import apps_common as C

R_E = 6371.0
LAT0, DLAT = 10.0, 0.533
THEATRES = [(20.0, 0.9), (60.0, 0.9)]
ALT_U = 20.0
R_SAT_SAT = 4200.0
R_SAT_AIR = 2500.0


def _geo(lat, lon, h):
    return np.array([(R_E + h) * np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                     (R_E + h) * np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                     (R_E + h) * np.sin(np.radians(lat))])


def geometry(n_u, nV=12, seed=0):
    """Satellite / UAV / ground positions of the design."""
    S, keep, _ = C.positions('iridium', limit=80)
    rng = np.random.default_rng(seed)
    per = n_u // 2
    U = []
    for (lon0, dlon) in THEATRES:
        for j in range(per):
            r_, c = j // 3, j % 3
            U.append(_geo(LAT0 + r_ * DLAT, lon0 + c * dlon, ALT_U))
    U = np.asarray(U)
    V = []
    for (lon0, dlon) in THEATRES:
        for _ in range(nV // 2):
            V.append(_geo(rng.uniform(LAT0 + 0.1, LAT0 + DLAT - 0.1),
                          rng.uniform(lon0 + 0.1, lon0 + 2 * dlon - 0.1), 0.0))
    return S, U, np.asarray(V)


def build_sagin(n_u, nV=12, seed=0):
    """Three-layer SAGIN: N = 80 satellites + n_u UAV relays + 12 gateways."""
    S, U, V = geometry(n_u, nV=nV, seed=seed)
    G = nx.Graph()
    for i in range(len(S)):
        G.add_node(('S', i), layer='space', p=S[i])
    for j in range(len(U)):
        G.add_node(('U', j), layer='air', p=U[j])
    for k in range(nV):
        G.add_node(('V', k), layer='ground', p=V[k])

    def _cap(d, t_c):
        return max(1, int(round(1000.0 * max(0.0, 1.0 - d / (2.0 * t_c)))))

    for a, b in cKDTree(S).query_pairs(R_SAT_SAT):
        d = float(np.linalg.norm(S[a] - S[b]))
        G.add_edge(('S', a), ('S', b), cap=_cap(d, R_SAT_SAT), dist=d)
    for i in range(len(S)):
        dd = np.linalg.norm(S[i] - U, axis=1)
        for j in np.where(dd < R_SAT_AIR)[0]:
            G.add_edge(('S', i), ('U', int(j)), cap=_cap(float(dd[j]), R_SAT_AIR),
                       dist=float(dd[j]))
    for k in range(nV):
        dd = np.linalg.norm(U - V[k], axis=1)
        for j in np.argsort(dd)[:3]:
            d = float(dd[j])
            G.add_edge(('U', int(j)), ('V', k), cap=_cap(d, 3000.0), dist=d)
    G.graph.update(n_u=n_u, N=G.number_of_nodes(), E=G.number_of_edges(),
                   design=f'SAGIN3(80,{n_u},12)')
    return G


def layer_counts(G):
    lay = nx.get_node_attributes(G, 'layer')
    out = {'space': 0, 'air': 0, 'ground': 0}
    for v in G.nodes():
        out[lay[v]] = out.get(lay[v], 0) + 1
    return out


# ---------------------------------------------------------------------------
# demand model: 10 gateway -> satellite routes, random demand vector per draw
# ---------------------------------------------------------------------------
def demand_sets(G, n_pairs=10, n_draws=10, seed=7, d0=40.0):
    nodes = list(G.nodes())
    grounds = [v for v in nodes if G.nodes[v]['layer'] == 'ground']
    sats = [v for v in nodes if G.nodes[v]['layer'] == 'space']
    rng = np.random.default_rng(seed)
    pairs = []
    tries = 0
    while len(pairs) < n_pairs and tries < 5000:
        tries += 1
        g = grounds[int(rng.integers(len(grounds)))]
        s = sats[int(rng.integers(len(sats)))]
        if nx.has_path(G, g, s):
            pairs.append((g, s))
    draws = []
    for _ in range(n_draws):
        u = rng.uniform(0.5, 1.5, len(pairs))
        draws.append(np.clip(u * d0, 1.0, None))
    return pairs, draws


# ---------------------------------------------------------------------------
# max-min fair rates (progressive filling on shortest-path routes)
# ---------------------------------------------------------------------------
def fair_rates(H, pairs, demand, max_iter=80):
    paths, x = [], []
    for j, (s, t) in enumerate(pairs):
        if s not in H or t not in H:
            paths.append(None)
            x.append(0.0)
            continue
        try:
            p = nx.shortest_path(H, s, t)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            paths.append(None)
            x.append(0.0)
            continue
        paths.append(p)
        x.append(float(demand[j]))
    x = np.asarray(x, float)
    for _ in range(max_iter):
        load = {}
        for j, p in enumerate(paths):
            if p is None or x[j] <= 0:
                continue
            for a, b in zip(p[:-1], p[1:]):
                load[(a, b)] = load.get((a, b), 0.0) + x[j]
        worst, we = 0.0, None
        for e, l in load.items():
            c = H[e[0]][e[1]].get('cap', 1)
            if l / c > worst:
                worst, we = l / c, e
        if we is None or worst <= 1.0 + 1e-12:
            break
        c = H[we[0]][we[1]].get('cap', 1)
        fac = c / load[we]
        for j, p in enumerate(paths):
            if p is not None and any((a, b) == we for a, b in zip(p[:-1], p[1:])):
                x[j] *= fac
    return x


def phi_dem(H, pairs, demand):
    """Service functional: sum_j min{d_j, x_j} with max-min fair x."""
    x = fair_rates(H, pairs, demand)
    return float(np.minimum(x, np.asarray(demand, float)).sum())


def phi_mf_proxy(H, pairs, demand):
    """Route-agnostic upper bound: sum_j min{d_j, maxflow_j} (report only)."""
    tot = 0.0
    for j, (s, t) in enumerate(pairs):
        if s not in H or t not in H:
            continue
        try:
            val = nx.maximum_flow(H, s, t, capacity='cap')[0]
        except nx.NetworkXError:
            val = 0.0
        tot += min(float(demand[j]), float(val))
    return tot


def profile_dem(G, pairs, demand, max_steps=None):
    """Greedy worst-case retention profile under Phi_dem."""
    N = G.number_of_nodes()
    phi0 = phi_dem(G, pairs, demand)
    if phi0 <= 0:
        return np.zeros(N + 1)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    H = G.copy()
    steps = N if max_steps is None else min(N, max_steps)
    for k in range(1, steps + 1):
        best_v, best = None, None
        for v in sorted(H.nodes()):
            H.remove_node(v)
            val = phi_dem(H, pairs, demand)
            H.add_node(v)
            for u in list(G.neighbors(v)):
                if u in H:
                    H.add_edge(v, u, **G[v][u])
            if best is None or val < best:
                best, best_v = val, v
        H.remove_node(best_v)
        prof[k] = best / phi0
    for k in range(steps + 1, N + 1):
        prof[k] = prof[steps]
    return prof
