# -*- coding: utf-8 -*-
"""Independent re-computation of the four exact-profile rows that verify-numbers
could not re-check (compute budget): scale-free N=22/23/24 and ER N=23.

Deliberately uses a *different* algorithm from the production code:
  production (apps_common.exact_profile): bitmask BFS on integer adjacency masks
  this script: union-find over the edge list, rebuilt per removal set
so agreement is evidence about the numbers, not about one implementation.
"""
import os
import sys
import time
import itertools
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import apps_common as C

OUT = C.OUT_DIR


def gcc_union_find(nodes, edges):
    """Largest connected component via union-find (independent implementation)."""
    idx = {v: i for i, v in enumerate(nodes)}
    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in edges:
        ru, rv = find(idx[u]), find(idx[v])
        if ru != rv:
            parent[ru] = rv
    cnt = {}
    for i in range(len(nodes)):
        r = find(i)
        cnt[r] = cnt.get(r, 0) + 1
    return max(cnt.values()) if cnt else 0


def exact_profile_uf(G):
    N = G.number_of_nodes()
    nodes = sorted(G.nodes())
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    phi0 = C.phi_gcc(G)
    prof = np.zeros(N + 1)
    prof[0] = 1.0
    for k in range(1, N + 1):
        best = None
        for S in itertools.combinations(range(N), k):
            Sset = set(S)
            keep = [nodes[i] for i in range(N) if i not in Sset]
            es = [(u, v) for (u, v) in edges if u not in Sset and v not in Sset]
            val = gcc_union_find(keep, es) / phi0
            if best is None or val < best:
                best = val
                if best <= 1.0 / phi0 + 1e-15:
                    break
        prof[k] = best
    return prof


def target_graphs():
    out = []
    for N in (22, 23, 24):
        ba = nx.barabasi_albert_graph(N, 2, seed=100 + N)
        G = ba if nx.is_connected(ba) else nx.complement(ba)
        out.append(('scale-free', N, nx.convert_node_labels_to_integers(G)))
    for p_try, seed in ((2.6 / 23, 223), (3.2 / 23, 323)):
        er = nx.gnp_random_graph(23, p_try, seed=seed)
        if nx.is_connected(er):
            out.append(('ER', 23, nx.convert_node_labels_to_integers(er)))
            break
    return out


def main():
    ref = {}
    for path in ('e6_exact_vs_bracket.csv',):
        with open(os.path.join(OUT, path), encoding='utf-8') as fh:
            head = fh.readline().strip().split(',')
            for line in fh:
                row = dict(zip(head, line.strip().split(',')))
                try:
                    key = (row['family'], int(row['N']))
                except Exception:
                    continue
                ref[key] = row
    rows = []
    for fam, N, G in target_graphs():
        t = time.time()
        p = exact_profile_uf(G)
        dt = time.time() - t
        eps = C.eps_uniform(p)
        L = C.lower_bracket(G)
        epsL = C.eps_uniform(L)
        key = (fam, N)
        r = ref.get(key)
        if r is None:
            print('no reference row for', key)
            continue
        d_eps = float(r['eps_exact']) - eps
        d_cap = float(r['capture_exact']) - epsL / eps
        rows.append([fam, N, G.number_of_edges(),
                     round(eps, 9), float(r['eps_exact']), float('%.2e' % d_eps),
                     round(epsL / eps, 9), float(r['capture_exact']),
                     float('%.2e' % d_cap), round(dt, 1)])
        print(f"{fam:<10} N={N:2d} eps_uf={eps:.9f} eps_csv={float(r['eps_exact']):.9f} "
              f"d={d_eps:.2e}  capture d={d_cap:.2e}  ({dt:.1f}s)")
    C.write_csv(os.path.join(OUT, 'e6_exact_crosscheck4.csv'),
                ['family', 'N', 'E', 'eps_exact_unionfind', 'eps_exact_csv', 'delta_eps',
                 'capture_exact_unionfind', 'capture_exact_csv', 'delta_capture', 'runtime_s'],
                rows)
    if rows:
        print('max |delta_eps| = %.2e ; max |delta_capture| = %.2e'
              % (max(abs(float(r[5])) for r in rows),
                 max(abs(float(r[8])) for r in rows)))
    print('->', os.path.join(OUT, 'e6_exact_crosscheck4.csv'))


if __name__ == '__main__':
    main()
