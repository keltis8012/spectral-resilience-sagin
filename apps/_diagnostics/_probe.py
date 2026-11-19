# -*- coding: utf-8 -*-
"""Diagnostic probe: constellation sizes, connectivity, profile timings."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apps_common as C
import networkx as nx

t0 = time.time()
print("=== 19 constellations (fixed epoch %s) ===" % C.RESEARCH_EPOCH.date())
print(f"{'name':<12}{'N':>5}{'E':>7}{'conn':>6}{'Delta':>6}{'rho1':>8}{'time':>7}")
rows = {}
for name in C.CONSTELLATIONS:
    t = time.time()
    G = C.build_constellation(name)
    N, E = G.number_of_nodes(), G.number_of_edges()
    conn = nx.is_connected(G) if N else False
    deg = [d for _, d in G.degree()]
    Delta = max(deg) if deg else 0
    rho1 = np.nan
    if conn:
        phi0 = C.phi_gcc(G)
        best = min(C.phi_gcc(G.subgraph([u for u in G if u != v])) for v in G.nodes())
        rho1 = best / phi0
    rows[name] = (N, E, conn, Delta, rho1)
    print(f"{name:<12}{N:>5}{E:>7}{str(conn):>6}{Delta:>6}{rho1:>8.3f}{time.time()-t:>7.1f}s")
print("build total %.1fs" % (time.time()-t0))

print("\n=== profile timing (myopic-adaptive) ===")
for name in ['iridium', 'sbas', 'beidou', 'starlink']:
    G = C.build_constellation(name)
    if not nx.is_connected(G):
        print(name, "disconnected, skip"); continue
    t = time.time(); p = C.profile_greedy(G); dt = time.time()-t
    t2 = time.time(); pm = C.profile_myopic_adaptive(G); dt2 = time.time()-t2
    L = C.lower_bracket(G)
    print(f"{name:<10} N={G.number_of_nodes():4d} greedy={dt:6.2f}s myopic={dt2:6.2f}s  intE={C.eps_uniform(p):.4f} intL={C.eps_uniform(L):.4f} capture={C.eps_uniform(L)/C.eps_uniform(pm):.4f}")

print("\n=== exact profile timing ===")
for N in [20, 23, 24]:
    G = nx.gnp_random_graph(N, 0.3, seed=7)
    if not nx.is_connected(G):
        G = nx.barabasi_albert_graph(N, 3, seed=7)
    t = time.time(); p, st = C.exact_profile(G); dt = time.time()-t
    print(f"N={N} status={st} time={dt:.2f}s  eps_exact={C.eps_uniform(p):.4f}")
    L = C.lower_bracket(G); pg = C.profile_greedy(G)
    print(f"   intL={C.eps_uniform(L):.4f} <= eps_exact={C.eps_uniform(p):.4f} <= eps_greedy={C.eps_uniform(pg):.4f}  ok={C.eps_uniform(L)<=C.eps_uniform(p)+1e-12<=C.eps_uniform(pg)+1e-12}")

print("\n=== trap families exact check (T6 equality on forests) ===")
for name, G in [('path', nx.path_graph(20)), ('star', nx.star_graph(19)), ('cycle', nx.cycle_graph(20))]:
    p, st = C.exact_profile(G)
    L = C.lower_bracket(G)
    print(f"{name:<6} eps_exact={C.eps_uniform(p):.4f} eps_L={C.eps_uniform(L):.4f} max|L-rho|={np.nanmax(np.abs(L-p)):.2e}")
print("\ntotal %.1fs" % (time.time()-t0))
