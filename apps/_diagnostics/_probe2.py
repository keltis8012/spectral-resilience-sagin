# -*- coding: utf-8 -*-
"""Probe 2: threat scenarios, exact bracket on trees, SAGIN + Phi_dem timing."""
import os, sys, time
import numpy as np
import networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apps_common as C

# ---------- 1) tree bracket check ----------
print("=== T6 bracket on trees (exact vs L) ===")
for name, G in [('path15', nx.path_graph(15)),
                ('bin_tree15', nx.balanced_tree(2, 3)),
                ('star15', nx.star_graph(14)),
                ('cycle15', nx.cycle_graph(15))]:
    N = G.number_of_nodes()
    p, st = C.exact_profile(G) if N <= 16 else (None, 'big')
    L = C.lower_bracket(G)
    d = np.nanmax(np.abs(L - p)) if p is not None else float('nan')
    i = int(np.nanargmax(np.abs(L - p))) if p is not None else -1
    print(f"{name:<12} N={N:2d} eps_exact={C.eps_uniform(p):.4f} eps_L={C.eps_uniform(L):.4f} maxgap={d:.4f} at k={i}  L_k={L[i]:.4f} exact_k={p[i]:.4f}")
    if name == 'bin_tree15':
        # explicit k=2 argument
        print("   k=2: L_2 = (13)/(1+3)/15 =", (15-2)/(1+3)/15, " exact = 7/15 =", 7/15)

# ---------- 2) Iridium-24 threat scenarios ----------
print("\n=== Iridium-24 threat scenarios (release TLE) ===")
sats = C.load_tles('iridium', limit=24)
from sgp4.api import Satrec
jd, fr = C.epoch_jd()
P = []
for _, l1, l2 in sats:
    e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
    P.append(np.asarray(r))
P = np.asarray(P)
for thr in (4035.0, 4200.0):
    G = nx.Graph(); G.add_nodes_from(range(len(P)))
    from scipy.spatial import cKDTree
    t = cKDTree(P)
    for a, b in t.query_pairs(thr):
        G.add_edge(a, b)
    N = G.number_of_nodes()
    phi0 = C.phi_gcc(G)
    prof_env = C.profile_myopic_adaptive(G)
    prof_hub = C.profile_static(G, 'betweenness')
    rng = np.random.default_rng(42)
    pr = np.zeros(N+1)
    for s in range(5):
        order = list(G.nodes()); rng.shuffle(order)
        pr += C.profile_attack_order(G, order)
    pr /= 5
    # debris: BFS from node 0, 5 cloud, rest random
    from collections import deque
    order=[]; vis={0}; q=deque([0])
    while q and len(order)<5:
        v=q.popleft(); order.append(v)
        for u in G.neighbors(v):
            if u not in vis: vis.add(u); q.append(u)
    rest=[v for v in G if v not in set(order)]; rng.shuffle(rest)
    prof_deb = C.profile_attack_order(G, order+rest)
    print(f"thr={thr:.0f} N={N} E={G.number_of_edges()} conn={nx.is_connected(G)}")
    for tag, p in [('envelope', prof_env), ('hub', prof_hub), ('debris', prof_deb), ('random', pr)]:
        print(f"   {tag:<9} eps={C.eps_uniform(p):.4f}")

# ---------- 3) Starlink 49 storm batch ----------
print("\n=== Starlink 49 low-orbit batch (release TLE) ===")
all_sats = C.load_tles('starlink', limit=300)
cand = []
for i, (_, l1, l2) in enumerate(all_sats):
    e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
    if e == 0:
        cand.append((float(np.linalg.norm(r) - 6378.137), i))
cand.sort()
batch = [all_sats[i] for _, i in cand[:49]]
P2 = []
for _, l1, l2 in batch:
    e, r, _ = Satrec.twoline2rv(l1, l2).sgp4(jd, fr)
    P2.append(np.asarray(r))
P2 = np.asarray(P2)
alts = np.array([np.linalg.norm(p) - 6378.137 for p in P2])
G2 = nx.Graph(); G2.add_nodes_from(range(len(P2)))
t2 = cKDTree(P2)
for a, b in t2.query_pairs(1500.0):
    G2.add_edge(a, b)
print(f"N={G2.number_of_nodes()} E={G2.number_of_edges()} conn={nx.is_connected(G2)} alt={alts.min():.0f}-{alts.max():.0f} km")
prof_env2 = C.profile_myopic_adaptive(G2)
order_storm = [int(i) for i in np.argsort(alts)]
prof_storm = C.profile_attack_order(G2, order_storm)
rng = np.random.default_rng(2022)
pr2 = np.zeros(G2.number_of_nodes()+1)
for s in range(5):
    order = list(G2.nodes()); rng.shuffle(order)
    pr2 += C.profile_attack_order(G2, order)
pr2 /= 5
for tag, p in [('envelope', prof_env2), ('storm', prof_storm), ('random', pr2)]:
    print(f"   {tag:<9} eps={C.eps_uniform(p):.4f}")
print("old targets: envelope .4347 storm .5327 random .6687")

# ---------- 4) SAGIN design + Phi_dem ----------
print("\n=== SAGIN three-layer design ===")
R_E = 6371.0
def geo(lat, lon, h):
    return np.array([(R_E+h)*np.cos(np.radians(lat))*np.cos(np.radians(lon)),
                     (R_E+h)*np.cos(np.radians(lat))*np.sin(np.radians(lon)),
                     (R_E+h)*np.sin(np.radians(lat))])
S80 = C.positions('iridium', limit=80)[0]
LAT0, DLAT = 10.0, 0.533
THEATRES = [(20.0, 0.9), (60.0, 0.9)]

def build_sagin(n_u, nV=12, seed=0):
    rng = np.random.default_rng(seed)
    per = n_u // 2
    U = []
    for (lon0, dlon) in THEATRES:
        for j in range(per):
            r_, c = j // 3, j % 3
            U.append(geo(LAT0 + r_*DLAT, lon0 + c*dlon, 20.0))
    U = np.asarray(U)
    V = []
    for (lon0, dlon) in THEATRES:
        for _ in range(nV//2):
            V.append(geo(rng.uniform(LAT0+0.1, LAT0+DLAT-0.1),
                         rng.uniform(lon0+0.1, lon0+2*dlon-0.1), 0.0))
    V = np.asarray(V)
    G = nx.Graph()
    for i in range(len(S80)): G.add_node(('S', i), layer='space')
    for j in range(len(U)): G.add_node(('U', j), layer='air')
    for k in range(nV): G.add_node(('V', k), layer='ground')
    ts = cKDTree(S80)
    for a, b in ts.query_pairs(4200.0): G.add_edge(('S', a), ('S', b))
    for i in range(len(S80)):
        for j in np.where(np.linalg.norm(S80[i]-U, axis=1) < 2500.0)[0]:
            G.add_edge(('S', i), ('U', int(j)))
    for k in range(nV):
        dd = np.linalg.norm(U - V[k], axis=1)
        for j in np.argsort(dd)[:3]:
            G.add_edge(('U', int(j)), ('V', k))
    return G, (S80, U, V)

for n_u in (6, 12, 24):
    t = time.time()
    G, geom = build_sagin(n_u)
    N, E = G.number_of_nodes(), G.number_of_edges()
    lay = nx.get_node_attributes(G, 'layer')
    print(f"n_u={n_u:2d} N={N} E={E} conn={nx.is_connected(G)} layers={{space:{sum(1 for v in G if lay[v]=='space')}, air:{sum(1 for v in G if lay[v]=='air')}, ground:{sum(1 for v in G if lay[v]=='ground')}}} build={time.time()-t:.2f}s")
